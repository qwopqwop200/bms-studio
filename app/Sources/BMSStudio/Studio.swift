import Foundation
import Observation
import AppKit
import UniformTypeIdentifiers

/// App model: the queue, the Library, chart settings and every action the window and the menu bar share.
@MainActor
@Observable
final class Studio {
    enum Selection: Hashable { case queue(UUID), library(UUID) }

    let engine = Engine()
    var queue: [QueueItem] = []
    var library: [SongResult] = [] { didSet { saveLibrary() } }
    var selection: Set<Selection> = []
    var defaults = ChartSettings() { didSet { saveDefaults() } }
    var editStyle: PlayStyle = .sp
    var editTable: [PlayStyle: String] = [.sp: "ladder", .dp: "ladder"]
    var showLinks = false
    var linkText = ""
    var outputFolder: URL = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Music/BMS Studio") {
        didSet { UserDefaults.standard.set(outputFolder.path, forKey: "outputFolder") }
    }

    // queue run state
    var running = false
    var currentID: UUID?
    var runStartedAt: Date?
    var runDone = 0

    init() {
        restore()
        engine.onEvent = { [weak self] ev, o in self?.handle(ev, o) }
    }

    // MARK: derived

    var selectedQueue: [QueueItem] {
        queue.filter { selection.contains(.queue($0.id)) }
    }
    var selectedLibrary: SongResult? {
        guard selection.count == 1, case .library(let id) = selection.first else { return nil }
        return library.first { $0.id == id }
    }
    /// Items whose settings the editor changes (selected and not started / finished).
    var editTargets: [QueueItem] { selectedQueue.filter(\.editable) }
    var editing: ChartSettings { editTargets.first?.settings ?? defaults }
    var waiting: [QueueItem] { queue.filter { $0.status == .waiting } }
    var runnable: [QueueItem] { waiting.filter(\.ready) }
    var canStart: Bool { !running && !runnable.isEmpty && engine.state == .ready }
    var current: QueueItem? { queue.first { $0.id == currentID } }

    func tables(_ s: PlayStyle) -> [LevelTable] { engine.tables[s] ?? [] }
    func table(_ s: PlayStyle) -> LevelTable? {
        tables(s).first { $0.id == editTable[s] } ?? tables(s).first
    }

    // MARK: editing

    func update(_ f: (inout ChartSettings) -> Void) {
        let ids = Set(editTargets.map(\.id))
        for i in queue.indices where ids.contains(queue[i].id) { f(&queue[i].settings) }
        f(&defaults)
    }

    func toggle(_ key: ChartKey) {
        let on = editing.charts.contains(key)
        update { if on { $0.charts.remove(key) } else { $0.charts.insert(key) } }
    }

    func setTitle(_ id: UUID, title: String? = nil, artist: String? = nil) {
        guard let i = queue.firstIndex(where: { $0.id == id }) else { return }
        if let title { queue[i].title = title }
        if let artist { queue[i].artist = artist }
    }

    // MARK: adding

    /// Adds sources to the queue. A source already waiting in the queue is selected instead of added twice; a
    /// finished one (done, failed, cancelled) can be added again as a new item.
    func add(_ sources: [String]) {
        var newSel: Set<Selection> = []
        for raw in sources {
            let s = Self.normalized(raw.trimmingCharacters(in: .whitespacesAndNewlines))
            guard !s.isEmpty else { continue }
            if let old = queue.first(where: { $0.source == s && !$0.status.isFinished }) {
                newSel.insert(.queue(old.id))
                continue
            }
            // Every new song starts from the plain defaults: no level, style Auto, scroll speed Off, stops off.
            let item = QueueItem(source: s, settings: ChartSettings())
            queue.append(item)
            newSel.insert(.queue(item.id))
            engine.send(["cmd": "inspect", "source": s, "item": item.id.uuidString])
        }
        if !newSel.isEmpty { selection = newSel }
    }

    /// Links / paths found in free text (one per word; commas and new lines separate too).
    static func links(in text: String) -> [String] {
        text.split(whereSeparator: { $0.isWhitespace || $0 == "," }).map(String.init)
            .filter { $0.hasPrefix("http") || FileManager.default.fileExists(atPath: ($0 as NSString).expandingTildeInPath) }
            .map { $0.hasPrefix("http") ? $0 : ($0 as NSString).expandingTildeInPath }
    }

    /// One spelling per YouTube video (youtu.be / m. / music. / shorts and tracking parameters like ?si= dropped),
    /// so the same video always maps to the same queue entry and download cache.
    static func normalized(_ s: String) -> String {
        guard s.hasPrefix("http"), let c = URLComponents(string: s), let host = c.host?.lowercased() else { return s }
        var id: String?
        if host.hasSuffix("youtu.be") {
            id = c.path.split(separator: "/").first.map(String.init)
        } else if host.hasSuffix("youtube.com") {
            if let v = c.queryItems?.first(where: { $0.name == "v" })?.value { id = v }
            let parts = c.path.split(separator: "/")
            if parts.count >= 2, ["shorts", "live", "embed"].contains(parts[0]) { id = String(parts[1]) }
        }
        guard let id, !id.isEmpty else { return s }
        return "https://www.youtube.com/watch?v=\(id)"
    }

    /// Returns how many links were found.
    @discardableResult
    func addLinks(_ text: String) -> Int {
        let found = Self.links(in: text)
        add(found)
        if !found.isEmpty { linkText = "" }
        return found.count
    }

    func openFiles() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.audio, .movie, .audiovisualContent, .folder]
        panel.allowsMultipleSelection = true
        panel.canChooseDirectories = true
        panel.message = "Choose songs or music videos. Folders add every song inside."
        panel.prompt = "Add to Queue"
        if panel.runModal() == .OK { addURLs(panel.urls) }
    }

    func addURLs(_ urls: [URL]) {
        var out: [String] = []
        let exts: Set<String> = ["mp3", "wav", "ogg", "flac", "m4a", "aac", "opus", "aiff", "aif", "wma",
                                 "mp4", "mkv", "webm", "mov", "avi", "m4v", "flv", "wmv", "mpg", "mpeg"]
        for u in urls {
            if !u.isFileURL { out.append(u.absoluteString); continue }
            var isDir: ObjCBool = false
            if FileManager.default.fileExists(atPath: u.path, isDirectory: &isDir), isDir.boolValue {
                let en = FileManager.default.enumerator(at: u, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles])
                let files = (en?.allObjects as? [URL] ?? []).filter { exts.contains($0.pathExtension.lowercased()) }
                out += files.map(\.path).sorted()
            } else if exts.contains(u.pathExtension.lowercased()) {
                out.append(u.path)
            }
        }
        add(out)
    }

    /// ⇧⌘V / link button: adds the links on the clipboard right away; with none there, opens the link field.
    func pasteLinks() {
        let clip = NSPasteboard.general.string(forType: .string) ?? ""
        if addLinks(clip) == 0 { showLinks = true }
    }

    func remove(_ ids: Set<UUID>) {
        for id in ids where id == currentID { cancelCurrent() }
        queue.removeAll { ids.contains($0.id) && $0.id != currentID }
        selection = selection.filter { if case .queue(let id) = $0 { return !ids.contains(id) } else { return true } }
    }

    func removeSelected() {
        remove(Set(selectedQueue.map(\.id)))
        let lib = selection.compactMap { s -> UUID? in if case .library(let id) = s { return id } else { return nil } }
        if !lib.isEmpty {
            library.removeAll { lib.contains($0.id) }
            selection = []
        }
    }

    func clearFinished() {
        queue.removeAll { $0.status.isFinished }
    }

    func retry(_ ids: Set<UUID>) {
        for i in queue.indices where ids.contains(queue[i].id) && queue[i].status != .running {
            queue[i].status = .waiting
            queue[i].fraction = 0
            queue[i].stage = nil
            queue[i].stagesSeen = []
            queue[i].result = nil
            if queue[i].inspectError != nil {
                queue[i].inspectError = nil
                queue[i].inspecting = true
                engine.send(["cmd": "inspect", "source": queue[i].source, "item": queue[i].id.uuidString])
            }
        }
    }

    // MARK: running

    func start() {
        guard canStart else { return }
        running = true
        runStartedAt = Date()
        runDone = 0
        next()
    }

    func stop() {
        running = false
        cancelCurrent()
    }

    func cancelCurrent() {
        if currentID != nil { engine.send(["cmd": "cancel"]) }
    }

    private func next() {
        guard running else { return }
        guard let item = runnable.first, let i = queue.firstIndex(where: { $0.id == item.id }) else {
            running = false
            currentID = nil
            NSApp.requestUserAttention(.informationalRequest)
            return
        }
        currentID = item.id
        queue[i].status = .running
        queue[i].startedAt = Date()
        queue[i].fraction = 0
        queue[i].stagesSeen = []
        queue[i].stage = nil
        let s = item.settings
        var tags: [String: Any] = [:]
        for k in Tag.allCases { tags[k.rawValue] = (s.tags[k] ?? .random).rawValue }
        var job: [String: Any] = [
            "item": item.id.uuidString, "source": item.source,
            "charts": s.sortedCharts.map { ["mode": $0.mode.rawValue, "table": $0.table, "level": $0.level] },
            "keysounds": s.keysounds, "bga": s.bga && (item.info?.hasVideo ?? false), "tags": tags,
            "soflan": s.soflan.rawValue, "soflan_strength": s.soflanStrength, "stops": s.soflan != .off && s.stops,
            "out_dir": outputFolder.path,
        ]
        if !item.title.isEmpty { job["title"] = item.title }
        if !item.artist.isEmpty { job["artist"] = item.artist }
        engine.send(["cmd": "generate", "job": job])
        // overlap the next download / conversion with this item's GPU work
        if let nxt = runnable.first(where: { $0.id != item.id }) {
            engine.send(["cmd": "prefetch", "source": nxt.source, "item": nxt.id.uuidString,
                         "bga": nxt.settings.bga && (nxt.info?.hasVideo ?? false)])
        }
    }

    /// Drops saved chart picks that are not on the current level ladder (e.g. levels from older versions).
    private func dropUnknownLevels() {
        func valid(_ k: ChartKey) -> Bool {
            tables(k.mode).contains { t in t.id == k.table && t.levels.contains { $0.level == k.level } }
        }
        let d = defaults.charts.filter(valid)
        if d != defaults.charts { defaults.charts = d }
        for i in queue.indices where queue[i].editable {
            let c = queue[i].settings.charts.filter(valid)
            if c != queue[i].settings.charts { queue[i].settings.charts = c }
        }
    }

    private func handle(_ ev: String, _ o: [String: Any]) {
        if ev == "ready" { dropUnknownLevels() }
        if ev == "engine_exit" {
            if let id = currentID, let i = queue.firstIndex(where: { $0.id == id }) {
                queue[i].status = .failed("The engine stopped unexpectedly.")
            }
            running = false
            currentID = nil
            return
        }
        if ev == "ready" { return }
        guard let sid = o["item"] as? String, let id = UUID(uuidString: sid),
              let i = queue.firstIndex(where: { $0.id == id }) else { return }
        switch ev {
        case "inspected":
            queue[i].inspecting = false
            queue[i].info = SourceInfo(title: o["title"] as? String ?? "", artist: o["artist"] as? String ?? "",
                                       duration: o["duration"] as? Double ?? 0,
                                       thumb: (o["thumb"] as? String).map { URL(fileURLWithPath: $0) },
                                       hasVideo: o["video"] as? Bool ?? false)
        case "progress":
            if let s = (o["stage"] as? String).flatMap(Stage.init(rawValue:)) {
                if queue[i].stage != s, let prev = queue[i].stage, !queue[i].stagesSeen.contains(prev) {
                    queue[i].stagesSeen.append(prev)
                }
                queue[i].stage = s
            }
            queue[i].stageDetail = o["detail"] as? String ?? ""
            queue[i].stageFraction = o["stage_fraction"] as? Double ?? 0
            queue[i].fraction = max(queue[i].fraction, o["fraction"] as? Double ?? 0)
        case "done":
            let sum = o["summary"] as? [String: Any] ?? [:]
            let res = SongResult(folder: URL(fileURLWithPath: o["folder"] as? String ?? ""),
                                 title: sum["title"] as? String ?? "", artist: sum["artist"] as? String ?? "",
                                 seconds: sum["seconds"] as? Double ?? 0, duration: sum["duration"] as? Double ?? 0,
                                 charts: (sum["charts"] as? [[String: Any]] ?? []).map(ChartResult.init))
            queue[i].result = res
            queue[i].status = .done
            queue[i].fraction = 1
            if let s = queue[i].stage, !queue[i].stagesSeen.contains(s) { queue[i].stagesSeen.append(s) }
            library.insert(res, at: 0)
            finishCurrent(id)
        case "cancelled":
            queue[i].status = running ? .cancelled : .waiting
            if !running { queue[i].fraction = 0; queue[i].stage = nil; queue[i].stagesSeen = [] }
            finishCurrent(id)
        case "error":
            let msg = o["message"] as? String ?? "Something went wrong."
            if (o["cmd"] as? String) == "inspect" {
                queue[i].inspecting = false
                queue[i].inspectError = msg
            } else if (o["cmd"] as? String) == "prefetch" {
                break
            } else {
                queue[i].status = .failed(msg)
                finishCurrent(id)
            }
        default:
            break
        }
    }

    private func finishCurrent(_ id: UUID) {
        guard currentID == id else { return }
        currentID = nil
        runDone += 1
        next()
    }

    // MARK: misc

    func chooseOutput() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.directoryURL = outputFolder
        panel.prompt = "Use Folder"
        if panel.runModal() == .OK, let url = panel.url { outputFolder = url }
    }

    func reveal(_ url: URL) { NSWorkspace.shared.activateFileViewerSelecting([url]) }

    // MARK: persistence

    private var supportDir: URL {
        let dir = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("BMS Studio", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func saveLibrary() {
        if let d = try? JSONEncoder().encode(Array(library.prefix(500))) {
            try? d.write(to: supportDir.appendingPathComponent("library.json"))
        }
    }

    private func saveDefaults() {
        if let d = try? JSONEncoder().encode(defaults) { UserDefaults.standard.set(d, forKey: "defaults4") }
    }

    private func restore() {
        let d = UserDefaults.standard
        if let data = d.data(forKey: "defaults4"), let s = try? JSONDecoder().decode(ChartSettings.self, from: data) {
            defaults = s
        }
        if let p = d.string(forKey: "outputFolder") { outputFolder = URL(fileURLWithPath: p) }
        if let data = try? Data(contentsOf: supportDir.appendingPathComponent("library.json")),
           let l = try? JSONDecoder().decode([SongResult].self, from: data) {
            library = l.filter { FileManager.default.fileExists(atPath: $0.folder.path) }
        }
        if let first = defaults.sortedCharts.first {
            editStyle = first.mode
            editTable[first.mode] = first.table
        }
    }
}
