import Foundation
import Observation

/// Bridge to the Python/MLX engine (engine/server.py, JSON lines). Models stay loaded for the whole session.
@MainActor
@Observable
final class Engine {
    enum State: Equatable { case stopped, loading, ready, failed(String) }

    var state: State = .stopped
    var tables: [PlayStyle: [LevelTable]] = [:]
    /// First launch: model download / check progress (nil while just loading).
    var loadingDetail: String?
    var loadingFraction: Double?
    /// Called for every event that belongs to a queue item.
    var onEvent: ((String, [String: Any]) -> Void)?

    private var process: Process?
    private var stdin: FileHandle?
    private var buffer = Data()

    /// Engine script: Settings, else $BMS_STUDIO_ENGINE, else the engine bundled in the app (Resources/engine).
    var serverPath: String {
        if let s = Self.setting("serverPath") { return s }
        if let e = ProcessInfo.processInfo.environment["BMS_STUDIO_ENGINE"], !e.isEmpty { return e }
        return Bundle.main.resourceURL?.appendingPathComponent("engine/server.py").path ?? "engine/server.py"
    }

    /// Python: Settings, else $BMS_STUDIO_PYTHON, else the first of the usual install locations that exists.
    var pythonPath: String {
        if let s = Self.setting("pythonPath") { return s }
        if let e = ProcessInfo.processInfo.environment["BMS_STUDIO_PYTHON"], !e.isEmpty { return e }
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first?
            .appendingPathComponent("BMS Studio/venv/bin/python").path
        let candidates = [support, "/opt/homebrew/bin/python3", "/usr/local/bin/python3", "/usr/bin/python3"]
        return candidates.compactMap { $0 }.first { FileManager.default.isExecutableFile(atPath: $0) } ?? "/usr/bin/python3"
    }

    private static func setting(_ key: String) -> String? {
        let v = UserDefaults.standard.string(forKey: key)?.trimmingCharacters(in: .whitespaces) ?? ""
        return v.isEmpty ? nil : (v as NSString).expandingTildeInPath
    }

    func start() {
        guard process == nil else { return }
        let p = Process()
        p.executableURL = URL(fileURLWithPath: pythonPath)
        p.arguments = ["-u", serverPath]
        p.currentDirectoryURL = URL(fileURLWithPath: serverPath).deletingLastPathComponent()
        var env = ProcessInfo.processInfo.environment
        env["PYTHONUNBUFFERED"] = "1"
        env["PATH"] = "/opt/homebrew/bin:/usr/local/bin:" + (env["PATH"] ?? "/usr/bin:/bin")
        env["OMP_NUM_THREADS"] = env["OMP_NUM_THREADS"] ?? "4"
        p.environment = env
        let inPipe = Pipe(), outPipe = Pipe(), errPipe = Pipe()
        p.standardInput = inPipe
        p.standardOutput = outPipe
        p.standardError = errPipe
        outPipe.fileHandleForReading.readabilityHandler = { [weak self] h in
            let d = h.availableData
            guard !d.isEmpty else { return }
            Task { @MainActor in self?.consume(d) }
        }
        errPipe.fileHandleForReading.readabilityHandler = { h in
            let d = h.availableData
            if !d.isEmpty { FileHandle.standardError.write(d) }
        }
        p.terminationHandler = { [weak self] proc in
            Task { @MainActor in
                guard let self else { return }
                self.process = nil
                if self.state != .stopped {
                    self.state = .failed("The engine exited (code \(proc.terminationStatus)). Check the Python in Settings: it needs the packages in requirements.txt.")
                    self.onEvent?("engine_exit", [:])
                }
            }
        }
        do {
            try p.run()
            process = p
            stdin = inPipe.fileHandleForWriting
            state = .loading
        } catch {
            state = .failed("Couldn’t start the engine: \(error.localizedDescription)")
        }
    }

    func restart() {
        state = .stopped
        process?.terminate()
        process = nil
        start()
    }

    func shutdown() {
        state = .stopped
        send(["cmd": "quit"])
        process?.terminate()
    }

    func send(_ obj: [String: Any]) {
        if process == nil { start() }
        guard let stdin, let d = try? JSONSerialization.data(withJSONObject: obj) else { return }
        stdin.write(d + Data([0x0A]))
    }

    private func consume(_ d: Data) {
        buffer.append(d)
        while let nl = buffer.firstIndex(of: 0x0A) {
            let line = buffer[buffer.startIndex..<nl]
            buffer.removeSubrange(buffer.startIndex...nl)
            guard let obj = try? JSONSerialization.jsonObject(with: line) as? [String: Any],
                  let ev = obj["event"] as? String else { continue }
            if ev == "status" {
                if let t = obj["tables"] as? [String: Any] { tables = Self.parseTables(t) }
                state = (obj["state"] as? String) == "ready" ? .ready : .loading
                loadingDetail = state == .ready ? nil : obj["detail"] as? String
                loadingFraction = state == .ready ? nil : obj["fraction"] as? Double
                if state == .ready { onEvent?("ready", obj) }
            } else if ev == "error", (obj["cmd"] as? String) == "load" {
                state = .failed(obj["message"] as? String ?? "The models failed to load.")
            } else if ev != "log" {
                onEvent?(ev, obj)
            }
        }
    }

    static func parseTables(_ t: [String: Any]) -> [PlayStyle: [LevelTable]] {
        var out: [PlayStyle: [LevelTable]] = [:]
        for style in PlayStyle.allCases {
            guard let arr = t[style.rawValue],
                  let d = try? JSONSerialization.data(withJSONObject: arr),
                  let tabs = try? JSONDecoder().decode([LevelTable].self, from: d) else { continue }
            out[style] = tabs
        }
        return out
    }

    func table(_ style: PlayStyle, _ id: String) -> LevelTable? { tables[style]?.first { $0.id == id } }
}
