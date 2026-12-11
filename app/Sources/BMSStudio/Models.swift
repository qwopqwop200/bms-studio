import Foundation

enum PlayStyle: String, CaseIterable, Identifiable, Codable {
    case sp = "SP", dp = "DP"
    var id: String { rawValue }
    var title: String { self == .sp ? "Single Play" : "Double Play" }
}

struct LevelRow: Identifiable, Hashable, Codable {
    let level: String
    let score: Double
    let hint: String
    var id: String { level }
}

struct LevelTable: Identifiable, Hashable, Codable {
    let id: String
    let name: String
    let symbol: String
    let levels: [LevelRow]
}

/// One requested chart: play style + level step of the single ladder (SP ☆1-☆11, sl0-sl12, st0-st12;
/// DP ☆1-☆11, ★1-★15). `table` is always "ladder".
struct ChartKey: Hashable, Codable, Comparable {
    var mode: PlayStyle
    var table: String = "ladder"
    var level: String
    /// Position on the ladder: sr < sl < st < dy < ★★ (SP), ☆ < ★ (DP), then the step number.
    var rank: Int { LevelTier.of(level).rawValue * 100 + (Int(level.filter(\.isNumber)) ?? 0) }
    static func < (a: ChartKey, b: ChartKey) -> Bool {
        (a.mode.rawValue, a.rank) < (b.mode.rawValue, b.rank)
    }
}

/// Auto (no request: the model decides) / Low / Mid / High request for a pattern tag (quantile within the level).
/// Random draws what a real chart of the same level would have (engine: uniform quantile; charge notes at the level's
/// measured rate). Low / Medium / High ask for that amount.
enum TagAmount: String, CaseIterable, Identifiable, Codable {
    case random, lo, mid, hi
    var id: String { rawValue }
    init(from decoder: Decoder) throws {        // settings saved before Random existed say "off"
        let raw = try decoder.singleValueContainer().decode(String.self)
        self = TagAmount(rawValue: raw) ?? .random
    }
    var title: String {
        switch self {
        case .random: "Random"
        case .lo: "Low"
        case .mid: "Medium"
        case .hi: "High"
        }
    }
}

enum Tag: String, CaseIterable, Identifiable, Codable {
    case chord, scratch, charge, peak
    var id: String { rawValue }
    var title: String {
        switch self {
        case .chord: "Chords"
        case .scratch: "Scratch"
        case .charge: "Charge Notes"
        case .peak: "Peak Density"
        }
    }
    var symbol: String {
        switch self {
        case .chord: "square.stack.3d.up"
        case .scratch: "record.circle"
        case .charge: "arrow.up.and.line.horizontal.and.arrow.down"
        case .peak: "chart.line.uptrend.xyaxis"
        }
    }
    var help: String {
        switch self {
        case .chord: "How often several keys are pressed together."
        case .scratch: "How much of the chart uses the turntable."
        case .charge: "Long notes you hold down. Random adds them as often as real charts of this level have them."
        case .peak: "How dense the hardest section gets compared with the rest."
        }
    }
}

/// Rows of the level picker.
enum LevelTier: Int, CaseIterable, Identifiable {
    case starlight, normal, satellite, stella, beyond, insane
    var id: Int { rawValue }
    static func of(_ level: String) -> LevelTier {
        if level.hasPrefix("sr") { return .starlight }
        if level.hasPrefix("☆") { return .normal }
        if level.hasPrefix("sl") { return .satellite }
        if level.hasPrefix("st") { return .stella }
        if level.hasPrefix("dy") || level.hasPrefix("★★") { return .beyond }
        return .insane
    }
    var title: String {
        switch self {
        case .starlight: "Starlight"
        case .normal: "Normal"
        case .satellite: "Satellite"
        case .stella: "Stella"
        case .beyond: "Overjoy"
        case .insane: "Insane"
        }
    }
    /// What the buttons show: the bare number where the row already names the tier.
    func short(_ level: String) -> String {
        switch self {
        case .beyond: level
        default: String(level.drop { !$0.isNumber })
        }
    }
}

enum SoflanMode: String, CaseIterable, Identifiable, Codable {
    case off, lo, mid, hi
    var id: String { rawValue }
    var title: String {
        switch self {
        case .off: "Off"
        case .lo: "Low"
        case .mid: "Medium"
        case .hi: "High"
        }
    }
}

/// Everything that decides the charts of one song. New queue items start from these defaults.
struct ChartSettings: Codable, Equatable {
    var charts: Set<ChartKey> = []
    var tags: [Tag: TagAmount] = [:]
    var keysounds = false
    var bga = true
    var soflan: SoflanMode = .off
    var soflanStrength = 0.75
    var stops = false  // STOPs ride on scroll speed changes (placed by the same head); used only when those are on

    var sortedCharts: [ChartKey] { charts.sorted() }
}

struct SourceInfo: Equatable {
    var title: String
    var artist: String
    var duration: Double
    var thumb: URL?
    var hasVideo: Bool
}

struct ChartResult: Codable, Hashable, Identifiable {
    var bms: URL
    var mode: String
    var table: String
    var level: String
    var symbol: String
    var notes: Int
    var bpm: Double
    var bpmChanges: Int
    var gimmicks: Int
    var stops: Int
    var measuredLevel: Double?
    var measuredLabel: String?
    var targetScore: Double
    var sounds: Int
    var candidates: Int
    var id: URL { bms }
    var label: String { "\(mode) \(symbol)\(level)" }

    init(_ d: [String: Any]) {
        bms = URL(fileURLWithPath: d["bms"] as? String ?? "")
        mode = d["mode"] as? String ?? ""
        table = d["table"] as? String ?? ""
        level = d["level"] as? String ?? ""
        symbol = d["symbol"] as? String ?? ""
        notes = d["notes"] as? Int ?? 0
        bpm = d["bpm"] as? Double ?? 0
        bpmChanges = d["bpm_changes"] as? Int ?? 0
        gimmicks = d["gimmicks"] as? Int ?? 0
        stops = d["stops"] as? Int ?? 0
        measuredLevel = d["measured_level"] as? Double
        measuredLabel = d["measured_label"] as? String
        targetScore = d["target_score"] as? Double ?? 0
        sounds = d["sounds"] as? Int ?? 0
        candidates = d["candidates"] as? Int ?? 0
    }
}

/// A finished song folder (kept in the Library).
struct SongResult: Codable, Hashable, Identifiable {
    var id = UUID()
    var date = Date()
    var folder: URL
    var title: String
    var artist: String
    var seconds: Double
    var duration: Double
    var charts: [ChartResult]
    var artwork: URL? {
        let stage = folder.appendingPathComponent("stage.png")
        return FileManager.default.fileExists(atPath: stage.path) ? stage : nil
    }
}

enum Stage: String, CaseIterable {
    case download, media, encode, decode, scoring, keysounds, write
    var title: String {
        switch self {
        case .download: "Downloading"
        case .media: "Preparing Media"
        case .encode: "Listening to the Song"
        case .decode: "Writing Notes"
        case .scoring: "Choosing the Best Charts"
        case .keysounds: "Separating Keysounds"
        case .write: "Saving BMS"
        }
    }
    var symbol: String {
        switch self {
        case .download: "arrow.down.circle"
        case .media: "film"
        case .encode: "waveform"
        case .decode: "music.note.list"
        case .scoring: "checkmark.seal"
        case .keysounds: "pianokeys"
        case .write: "square.and.arrow.down"
        }
    }
}

enum ItemStatus: Equatable {
    case waiting, running, done, failed(String), cancelled
    var isFinished: Bool {
        switch self {
        case .done: true
        default: false
        }
    }
}

struct QueueItem: Identifiable, Equatable {
    let id = UUID()
    var source: String
    var info: SourceInfo?
    var inspecting = true
    var inspectError: String?
    var title = ""
    var artist = ""
    var settings: ChartSettings
    var status: ItemStatus = .waiting
    // progress
    var stage: Stage?
    var stageDetail = ""
    var stageFraction = 0.0
    var fraction = 0.0
    var stagesSeen: [Stage] = []
    var startedAt: Date?
    var result: SongResult?

    var isURL: Bool { source.hasPrefix("http") }
    var displayTitle: String {
        if !title.isEmpty { return title }
        if let t = info?.title, !t.isEmpty { return t }
        return isURL ? source : URL(fileURLWithPath: source).deletingPathExtension().lastPathComponent
    }
    var displayArtist: String { artist.isEmpty ? (info?.artist ?? "") : artist }
    var ready: Bool { !inspecting && inspectError == nil && !settings.charts.isEmpty }
    var editable: Bool { status != .running && !status.isFinished }
}

extension TimeInterval {
    var clock: String {
        let s = Int(self.rounded())
        return s >= 3600 ? String(format: "%d:%02d:%02d", s / 3600, s / 60 % 60, s % 60)
                         : String(format: "%d:%02d", s / 60, s % 60)
    }
}
