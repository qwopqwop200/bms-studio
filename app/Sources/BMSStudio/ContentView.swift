import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @Environment(Studio.self) private var studio
    @State private var dropTargeted = false

    var body: some View {
        NavigationSplitView {
            Sidebar()
                .navigationSplitViewColumnWidth(min: 240, ideal: 280, max: 380)
        } detail: {
            Detail()
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .safeAreaInset(edge: .top, spacing: 0) { EngineStatus() }
                .safeAreaInset(edge: .bottom, spacing: 0) {
                    if !studio.queue.isEmpty { QueueBar() }
                }
        }
        .toolbar {
            ToolbarItemGroup(placement: .primaryAction) {
                Button { studio.openFiles() } label: { Label("Add Files", systemImage: "plus") }
                    .help("Add songs or videos to the queue (⌘O)")
                Button { studio.showLinks = true } label: { Label("Add Links", systemImage: "link.badge.plus") }
                    .help("Add YouTube links (⇧⌘V pastes the clipboard)")
                    .popover(isPresented: Bindable(studio).showLinks, arrowEdge: .bottom) { LinkPopover() }
            }
        }
        .dropDestination(for: URL.self) { urls, _ in
            studio.addURLs(urls)
            return !urls.isEmpty
        } isTargeted: { dropTargeted = $0 }
        .overlay {
            if dropTargeted && !studio.queue.isEmpty {
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .strokeBorder(Color.accentColor, lineWidth: 3)
                    .padding(6)
                    .allowsHitTesting(false)
            }
        }
        .environment(\.dropTargeted, dropTargeted)
    }
}

private struct DropTargetedKey: EnvironmentKey { static let defaultValue = false }
extension EnvironmentValues {
    var dropTargeted: Bool {
        get { self[DropTargetedKey.self] }
        set { self[DropTargetedKey.self] = newValue }
    }
}

struct Detail: View {
    @Environment(Studio.self) private var studio

    var body: some View {
        let sel = studio.selectedQueue
        if let lib = studio.selectedLibrary {
            ResultView(result: lib)
        } else if studio.queue.isEmpty && studio.selection.isEmpty {
            DropZone()
        } else if sel.count == 1, let item = sel.first, item.status == .running {
            ProgressPanel(item: item)
        } else if sel.count == 1, let item = sel.first, item.status == .done, let r = item.result {
            ResultView(result: r)
        } else if !sel.isEmpty {
            EditorView()
        } else {
            ContentUnavailableView {
                Label("\(studio.queue.count) Songs in the Queue", systemImage: "music.note.list")
            } description: {
                Text("Select songs to change their charts. Select several to change them together.")
            } actions: {
                Button("Select All Waiting") {
                    studio.selection = Set(studio.waiting.map { .queue($0.id) })
                }
            }
        }
    }
}

// MARK: - sidebar

struct Sidebar: View {
    @Environment(Studio.self) private var studio

    var body: some View {
        @Bindable var studio = studio
        List(selection: $studio.selection) {
            Section {
                if studio.queue.isEmpty {
                    Text("Drop songs, videos or folders anywhere in the window.")
                        .font(.callout)
                        .fixedSize(horizontal: false, vertical: true)
                        .foregroundStyle(.secondary)
                        .selectionDisabled()
                }
                ForEach(studio.queue) { item in
                    QueueRow(item: item)
                        .tag(Studio.Selection.queue(item.id))
                        .contextMenu { queueMenu(item) }
                }
                .onMove { from, to in studio.queue.move(fromOffsets: from, toOffset: to) }
            } header: {
                HStack {
                    Text("Queue")
                    Spacer()
                    if studio.queue.contains(where: { $0.status.isFinished }) {
                        Button("Clear Done") { studio.clearFinished() }
                            .buttonStyle(.borderless)
                            .font(.caption)
                    }
                }
            }
            if !studio.library.isEmpty {
                Section("Library") {
                    ForEach(studio.library) { r in
                        LibraryRow(result: r)
                            .tag(Studio.Selection.library(r.id))
                            .contextMenu {
                                Button("Show in Finder") { studio.reveal(r.folder) }
                                Divider()
                                Button("Remove from Library") {
                                    studio.library.removeAll { $0.id == r.id }
                                }
                            }
                    }
                }
            }
        }
        .listStyle(.sidebar)
        .onDeleteCommand { studio.removeSelected() }
    }

    @ViewBuilder
    private func queueMenu(_ item: QueueItem) -> some View {
        let ids = studio.selection.contains(.queue(item.id)) ? Set(studio.selectedQueue.map(\.id)) : [item.id]
        if item.status.isFinished, let r = item.result {
            Button("Show in Finder") { studio.reveal(r.folder) }
        }
        if case .failed = item.status { Button("Try Again") { studio.retry(ids) } }
        if item.status == .cancelled { Button("Try Again") { studio.retry(ids) } }
        if item.status == .running { Button("Cancel") { studio.cancelCurrent() } }
        Divider()
        Button(ids.count > 1 ? "Remove \(ids.count) from Queue" : "Remove from Queue", role: .destructive) {
            studio.remove(ids)
        }
    }
}

struct QueueRow: View {
    let item: QueueItem

    var body: some View {
        HStack(spacing: 10) {
            ZStack {
                Artwork(url: item.info?.thumb, size: 36, radius: 7, aspect: 16 / 9)
                if item.inspecting { ProgressView().controlSize(.mini) }
            }
            VStack(alignment: .leading, spacing: 3) {
                Text(item.displayTitle)
                    .lineLimit(1)
                status
            }
            Spacer(minLength: 0)
        }
        .padding(.vertical, 3)
    }

    @ViewBuilder private var status: some View {
        switch item.status {
        case .running:
            ProgressView(value: item.fraction)
                .progressViewStyle(.linear)
                .controlSize(.mini)
        case .done:
            Label("\(item.result?.charts.count ?? 0) charts", systemImage: "checkmark.circle.fill")
                .font(.subheadline)
                .foregroundStyle(.green)
        case .failed(let m):
            Label("Failed", systemImage: "exclamationmark.triangle.fill")
                .font(.subheadline)
                .foregroundStyle(.orange)
                .help(m)
        case .cancelled:
            Label("Cancelled", systemImage: "stop.circle")
                .font(.subheadline)
                .foregroundStyle(.secondary)
        case .waiting:
            if let e = item.inspectError {
                Label("Can’t read", systemImage: "exclamationmark.triangle.fill")
                    .font(.subheadline).foregroundStyle(.orange).help(e)
            } else if item.settings.charts.isEmpty {
                Label("Choose a level", systemImage: "exclamationmark.circle")
                    .font(.subheadline).foregroundStyle(.orange)
            } else {
                Text(item.settings.sortedCharts.map { "\($0.mode.rawValue) \(Symbols.of($0.table))\($0.level)" }
                    .joined(separator: " · "))
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
        }
    }
}

struct LibraryRow: View {
    let result: SongResult

    var body: some View {
        HStack(spacing: 10) {
            Artwork(url: result.artwork, size: 36, radius: 7, aspect: 4 / 3)
            VStack(alignment: .leading, spacing: 3) {
                Text(result.title).lineLimit(1)
                Text(result.charts.map(\.label).joined(separator: " · "))
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
        }
        .padding(.vertical, 3)
    }
}

/// Table symbols for compact labels (tables load with the engine; these keep rows readable before that).
enum Symbols {
    static func of(_ table: String) -> String {
        switch table {
        default: ""          // single ladder: the level label carries its own symbol (☆5, sl3, st2, ★12)
        }
    }
}

// MARK: - toolbar status

/// Engine state shown only when it matters: a quiet line while the models load, an inline message if the engine
/// stops. Nothing when ready — the Generate button being enabled says it.
struct EngineStatus: View {
    @Environment(Studio.self) private var studio

    var body: some View {
        switch studio.engine.state {
        case .ready, .loading, .stopped:
            EmptyView()   // loading shows quietly at the bottom (EngineLoading), only errors get a banner
        case .failed(let msg):
            HStack(spacing: 10) {
                Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange)
                Text(msg).font(.callout).lineLimit(2)
                Spacer()
                Button("Restart Engine") { studio.engine.restart() }
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 10)
            .background(.orange.opacity(0.1))
            .overlay(alignment: .bottom) { Divider() }
        }
    }
}

/// Artwork with a soft placeholder.
struct Artwork: View {
    let url: URL?
    var size: CGFloat
    var radius: CGFloat = 14
    var aspect: CGFloat = 1

    var body: some View {
        ZStack {
            RoundedRectangle(cornerRadius: radius, style: .continuous)
                .fill(.quaternary)
            if let url, let img = NSImage(contentsOf: url) {
                Image(nsImage: img)
                    .resizable()
                    .aspectRatio(contentMode: .fill)
            } else {
                Image(systemName: "music.note")
                    .font(.system(size: size * 0.4, weight: .medium))
                    .foregroundStyle(.secondary)
            }
        }
        .frame(width: size * aspect, height: size)
        .clipShape(RoundedRectangle(cornerRadius: radius, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: radius, style: .continuous).strokeBorder(.separator, lineWidth: 0.5))
    }
}

struct Chip: View {
    let text: String
    var symbol: String? = nil
    var tint: Color = .secondary

    var body: some View {
        HStack(spacing: 4) {
            if let symbol { Image(systemName: symbol) }
            Text(text)
        }
        .font(.subheadline.weight(.medium))
        .foregroundStyle(tint)
        .padding(.horizontal, 8)
        .padding(.vertical, 3)
        .background(tint.opacity(0.12), in: Capsule())
    }
}

struct InlineMessage: View {
    let text: String
    let symbol: String
    let tint: Color

    var body: some View {
        Label {
            Text(text).font(.callout).textSelection(.enabled)
        } icon: {
            Image(systemName: symbol).foregroundStyle(tint)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background(tint.opacity(0.1), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
    }
}

// MARK: - add links

struct LinkPopover: View {
    @Environment(Studio.self) private var studio
    @State private var text = ""
    @FocusState private var focused: Bool

    var body: some View {
        let n = Studio.links(in: text).count
        VStack(alignment: .leading, spacing: 12) {
            Text("Add Links").font(.headline)
            TextEditor(text: $text)
                .font(.body)
                .scrollContentBackground(.hidden)
                .padding(6)
                .background(.background, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).strokeBorder(.separator))
                .frame(width: 420, height: 110)
                .focused($focused)
                .overlay(alignment: .topLeading) {
                    if text.isEmpty {
                        Text("Paste YouTube links, one per line")
                            .foregroundStyle(.tertiary).padding(.horizontal, 11).padding(.vertical, 6)
                            .allowsHitTesting(false)
                    }
                }
            HStack {
                Text(n == 0 ? "No links yet" : "\(n) \(n == 1 ? "link" : "links")")
                    .font(.callout).foregroundStyle(.secondary)
                Spacer()
                Button("Cancel") { studio.showLinks = false }
                    .keyboardShortcut(.cancelAction)
                Button("Add to Queue") {
                    studio.addLinks(text)
                    studio.showLinks = false
                }
                .keyboardShortcut(.defaultAction)
                .buttonStyle(.borderedProminent)
                .disabled(n == 0)
            }
        }
        .padding(16)
        .onAppear {
            let clip = NSPasteboard.general.string(forType: .string) ?? ""
            let found = Studio.links(in: clip).filter { $0.hasPrefix("http") }
            if !found.isEmpty { text = found.joined(separator: "\n") }
            focused = true
        }
    }
}

/// Model loading / first-launch download, shown small at the bottom of the window (empty state and queue bar).
struct EngineLoading: View {
    @Environment(Studio.self) private var studio

    var body: some View {
        HStack(spacing: 8) {
            if let f = studio.engine.loadingFraction {
                ProgressView(value: f).progressViewStyle(.circular).controlSize(.small)
            } else {
                ProgressView().controlSize(.small)
            }
            Text(studio.engine.loadingDetail.map { $0 + "…" } ?? "Loading the chart model…")
                .font(.callout)
                .foregroundStyle(.secondary)
                .monospacedDigit()
        }
    }
}
