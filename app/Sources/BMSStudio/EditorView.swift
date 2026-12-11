import SwiftUI

// MARK: - empty state

struct DropZone: View {
    @Environment(Studio.self) private var studio
    @Environment(\.dropTargeted) private var targeted

    var body: some View {
        @Bindable var studio = studio
        VStack(spacing: 24) {
            VStack(spacing: 14) {
                Image(systemName: "square.stack.3d.down.forward")
                    .font(.system(size: 54, weight: .regular))
                    .foregroundStyle(targeted ? Color.accentColor : .secondary)
                    .symbolEffect(.bounce, value: targeted)
                Text("Drop Songs, Videos or Folders")
                    .font(.title)
                    .fontWeight(.semibold)
                Text("Add as many as you like — each becomes a ready-to-play BMS folder with BGM,\nbackground video and artwork. You can pick several levels per song.")
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
            }
            HStack(spacing: 8) {
                TextField("Paste one or more YouTube links", text: $studio.linkText)
                    .textFieldStyle(.roundedBorder)
                    .frame(width: 360)
                    .onSubmit { studio.addLinks(studio.linkText) }
                Button("Add") { studio.addLinks(studio.linkText) }
                    .disabled(studio.linkText.trimmingCharacters(in: .whitespaces).isEmpty)
            }
            .controlSize(.large)
            HStack(spacing: 12) {
                Rectangle().fill(.separator).frame(width: 60, height: 1)
                Text("or").font(.callout).foregroundStyle(.tertiary)
                Rectangle().fill(.separator).frame(width: 60, height: 1)
            }
            Button {
                studio.openFiles()
            } label: {
                Label("Choose Files…", systemImage: "folder")
            }
            .controlSize(.large)
            .buttonStyle(.borderedProminent)
        }
        .padding(40)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .overlay(alignment: .bottom) {
            if studio.engine.state == .loading || studio.engine.state == .stopped {
                EngineLoading().padding(.bottom, 44).transition(.opacity)
            }
        }
        .animation(.default, value: studio.engine.state)
        .background {
            RoundedRectangle(cornerRadius: 22, style: .continuous)
                .strokeBorder(targeted ? Color.accentColor : Color.secondary.opacity(0.35),
                              style: StrokeStyle(lineWidth: targeted ? 2.5 : 1.5, dash: [8, 6]))
                .background(RoundedRectangle(cornerRadius: 22, style: .continuous)
                    .fill(targeted ? Color.accentColor.opacity(0.06) : .clear))
                .padding(24)
        }
    }
}

// MARK: - editor (one or many selected songs)

struct EditorView: View {
    @Environment(Studio.self) private var studio

    var body: some View {
        let targets = studio.editTargets
        Form {
            Section { header }
            if targets.isEmpty {
                Section {
                    Text("These songs are finished or generating. Select waiting songs to change their charts.")
                        .foregroundStyle(.secondary)
                }
            } else {
                ChartsSection()
                StyleSection()
                ExtrasSection()
                Section("Output") {
                    LabeledContent("Save To") {
                        HStack {
                            Text(studio.outputFolder.path.replacingOccurrences(of: NSHomeDirectory(), with: "~"))
                                .lineLimit(1).truncationMode(.middle)
                                .foregroundStyle(.secondary)
                            Button("Change…") { studio.chooseOutput() }
                        }
                    }
                }
            }
        }
        .formStyle(.grouped)
        .navigationTitle(targets.count > 1 ? "\(targets.count) Songs" : (studio.selectedQueue.first?.displayTitle ?? ""))
    }

    @ViewBuilder private var header: some View {
        let sel = studio.selectedQueue
        if sel.count == 1, let item = sel.first {
            SourceCard(item: item)
        } else {
            HStack(spacing: 16) {
                ZStack {
                    ForEach(Array(sel.prefix(3).enumerated()), id: \.element.id) { i, it in
                        Artwork(url: it.info?.thumb, size: 62, radius: 9, aspect: 16 / 9)
                            .rotationEffect(.degrees(Double(i - 1) * 5))
                            .offset(x: CGFloat(i) * 8, y: CGFloat(i) * -4)
                            .shadow(color: .black.opacity(0.15), radius: 4, y: 2)
                    }
                }
                .frame(width: 130, height: 76)
                VStack(alignment: .leading, spacing: 4) {
                    Text("\(sel.count) Songs Selected")
                        .font(.title3.weight(.semibold))
                    Text("Changes apply to every selected song that hasn’t started yet.")
                        .foregroundStyle(.secondary)
                    let total = sel.reduce(0.0) { $0 + ($1.info?.duration ?? 0) }
                    if total > 0 { Chip(text: "\(total.clock) total", symbol: "clock") }
                }
                Spacer()
            }
            .padding(.vertical, 4)
        }
    }
}

struct SourceCard: View {
    @Environment(Studio.self) private var studio
    let item: QueueItem

    var body: some View {
        HStack(alignment: .top, spacing: 16) {
            ZStack {
                Artwork(url: item.info?.thumb, size: 99, radius: 10, aspect: 16 / 9)
                if item.inspecting { ProgressView().controlSize(.small) }
            }
            VStack(alignment: .leading, spacing: 8) {
                if item.inspecting {
                    Text(item.isURL ? "Reading link…" : "Reading file…").font(.headline)
                    Text(item.source)
                        .font(.callout).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
                } else {
                    TextField("Title", text: Binding(get: { item.title }, set: { studio.setTitle(item.id, title: $0) }),
                              prompt: Text(item.info?.title ?? "Title"))
                        .textFieldStyle(.plain)
                        .labelsHidden()
                        .font(.title3.weight(.semibold))
                        .help("Title written to the BMS. Leave empty to use the source’s title.")
                    TextField("Artist", text: Binding(get: { item.artist }, set: { studio.setTitle(item.id, artist: $0) }),
                              prompt: Text(item.info?.artist.isEmpty == false ? item.info!.artist : "Artist"))
                        .textFieldStyle(.plain)
                        .labelsHidden()
                        .foregroundStyle(.secondary)
                    HStack(spacing: 6) {
                        if let d = item.info?.duration, d > 0 {
                            Chip(text: d.clock, symbol: "clock")
                            if d > 300 { Chip(text: "First 5:00 charted", symbol: "scissors", tint: .orange) }
                        }
                        Chip(text: item.info?.hasVideo == true ? "Video" : "Audio",
                             symbol: item.info?.hasVideo == true ? "film" : "waveform")
                        if item.isURL { Chip(text: "YouTube", symbol: "link") }
                    }
                }
                if let err = item.inspectError {
                    InlineMessage(text: err, symbol: "exclamationmark.triangle.fill", tint: .orange)
                }
                if case .failed(let m) = item.status {
                    InlineMessage(text: m, symbol: "exclamationmark.triangle.fill", tint: .orange)
                }
            }
            Spacer(minLength: 0)
        }
        .padding(.vertical, 4)
    }
}

struct ChartsSection: View {
    @Environment(Studio.self) private var studio

    var body: some View {
        @Bindable var studio = studio
        let s = studio.editing
        Section {
            Picker("Play Style", selection: $studio.editStyle) {
                ForEach(PlayStyle.allCases) { Text($0.title).tag($0) }
            }
            .pickerStyle(.segmented)
            LevelGrid()
            if !s.charts.isEmpty {
                VStack(alignment: .leading, spacing: 8) {
                    Text("Charts to Make")
                    FlowLayout(spacing: 6) {
                        ForEach(s.sortedCharts, id: \.self) { k in
                            Button {
                                studio.toggle(k)
                            } label: {
                                HStack(spacing: 4) {
                                    Text("\(k.mode.rawValue) \(Symbols.of(k.table))\(k.level)")
                                    Image(systemName: "xmark").font(.caption2.weight(.bold))
                                }
                                .font(.callout.weight(.medium))
                                .padding(.horizontal, 10).padding(.vertical, 4)
                                .background(Color.accentColor.opacity(0.15), in: Capsule())
                                .foregroundStyle(Color.accentColor)
                            }
                            .buttonStyle(.plain)
                            .help("Remove this chart")
                        }
                    }
                }
                .padding(.vertical, 2)
            }
        } header: {
            Text("Charts")
        } footer: {
            if s.charts.isEmpty {
                Text("Pick at least one level.").foregroundStyle(.orange)
            } else {
                Text(s.charts.count == 1
                     ? "Pick more levels to make several charts of the same song. They are generated together in one GPU batch, so extra levels cost much less than another song."
                     : "\(s.charts.count) charts per song, generated together in one GPU batch (16 candidates each, the closest to the level is kept).")
            }
        }
    }
}

struct LevelGrid: View {
    @Environment(Studio.self) private var studio

    var body: some View {
        let style = studio.editStyle
        let table = studio.table(style)
        let rows = Dictionary(grouping: table?.levels ?? [], by: { LevelTier.of($0.level) })
        let cols = Array(repeating: GridItem(.flexible(minimum: 28), spacing: 6),
                         count: max(1, rows.values.map(\.count).max() ?? 1))
        VStack(alignment: .leading, spacing: 10) {
            if rows.isEmpty {
                Text("Loading levels…").font(.callout).foregroundStyle(.secondary)
            }
            ForEach(LevelTier.allCases.filter { rows[$0] != nil }) { tier in
                HStack(alignment: .center, spacing: 12) {
                    Text(tier.title)
                        .font(.callout)
                        .foregroundStyle(.secondary)
                        .frame(width: 72, alignment: .leading)
                    LazyVGrid(columns: cols, alignment: .leading, spacing: 6) {
                        ForEach(rows[tier] ?? []) { lv in
                            LevelButton(key: ChartKey(mode: style, table: table?.id ?? "ladder", level: lv.level),
                                        text: tier.short(lv.level))
                        }
                    }
                }
            }
        }
        .padding(.vertical, 4)
    }
}

struct LevelButton: View {
    @Environment(Studio.self) private var studio
    let key: ChartKey
    let text: String

    var body: some View {
        let on = studio.editing.charts.contains(key)
        Button {
            studio.toggle(key)
        } label: {
            Text(text)
                .font(.callout.weight(on ? .semibold : .regular).monospacedDigit())
                .lineLimit(1)
                .minimumScaleFactor(0.8)
                .frame(maxWidth: .infinity, minHeight: 26)
                .foregroundStyle(on ? Color.white : Color.primary)
                .background(on ? AnyShapeStyle(Color.accentColor) : AnyShapeStyle(.quaternary),
                            in: RoundedRectangle(cornerRadius: 7, style: .continuous))
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help("\(key.mode.rawValue) \(key.level)")
        .accessibilityLabel("\(key.mode.rawValue) \(key.level)")
        .accessibilityAddTraits(on ? .isSelected : [])
    }
}

/// Scroll speed changes and STOPs, shown as the last rows of the Style section.
struct TempoRows: View {
    @Environment(Studio.self) private var studio

    var body: some View {
        let s = studio.editing
        Group {
            LabeledContent {
                Picker("Scroll Speed Changes", selection: Binding(get: { s.soflan }, set: { v in studio.update { $0.soflan = v } })) {
                    ForEach(SoflanMode.allCases) { Text($0.title).tag($0) }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .frame(width: 280)
            } label: {
                Label("Scroll Speed Changes", systemImage: "speedometer")
                Text("BPM gimmicks where the music calls for them. The song’s own tempo changes are always kept.")
            }
            if s.soflan != .off {
                LabeledContent {
                    Slider(value: Binding(get: { s.soflanStrength }, set: { v in studio.update { $0.soflanStrength = v } }),
                           in: 0.25...1.5, step: 0.25) {
                        Text("Strength")
                    } minimumValueLabel: {
                        Image(systemName: "tortoise")
                    } maximumValueLabel: {
                        Image(systemName: "hare")
                    }
                    .labelsHidden()
                    .frame(width: 280)
                } label: {
                    Label("Strength", systemImage: "gauge.with.dots.needle.50percent")
                    Text("How far the scroll speed moves (×\(String(format: "%.2g", pow(2, s.soflanStrength)))).")
                }
            }
            Toggle(isOn: Binding(get: { s.stops }, set: { v in studio.update { $0.stops = v } })) {
                HStack(spacing: 6) {
                    Label("Stops", systemImage: "pause.circle")
                    ExperimentalBadge()
                }
                Text(s.soflan == .off ? "Brief scroll freezes. Turn on scroll speed changes to use them — both are placed together."
                                      : "Brief scroll freezes, placed together with the speed changes.")
            }
            .disabled(s.soflan == .off)
        }
    }
}

struct StyleSection: View {
    @Environment(Studio.self) private var studio

    var body: some View {
        Section {
            ForEach(Tag.allCases) { tag in
                LabeledContent {
                    Picker(tag.title, selection: Binding(get: { studio.editing.tags[tag] ?? .random },
                                                         set: { v in studio.update { $0.tags[tag] = v } })) {
                        ForEach(TagAmount.allCases) { Text($0.title).tag($0) }
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .frame(width: 280)
                } label: {
                    Label(tag.title, systemImage: tag.symbol)
                    Text(tag.help)
                }
            }
            TempoRows()
        } header: {
            Text("Style")
        } footer: {
            Text("Amounts are relative to other charts of the same level. Random picks a fresh mix each time, like a real chart of that level would have; scroll speed is never random.")
        }
    }
}

/// Orange "Experimental" capsule next to a toggle's title.
struct ExperimentalBadge: View {
    var body: some View {
        Text("Experimental")
            .font(.caption.weight(.semibold))
            .foregroundStyle(.orange)
            .padding(.horizontal, 6).padding(.vertical, 1)
            .background(.orange.opacity(0.14), in: Capsule())
    }
}

struct ExtrasSection: View {
    @Environment(Studio.self) private var studio

    var body: some View {
        let s = studio.editing
        let anyVideo = studio.editTargets.contains { $0.info?.hasVideo == true }
        Section("Extras") {
            Toggle(isOn: Binding(get: { s.keysounds }, set: { v in studio.update { $0.keysounds = v } })) {
                HStack(spacing: 6) {
                    Label("Keysounds", systemImage: "pianokeys")
                    ExperimentalBadge()
                }
                Text("Separates the song into one sound per note, so every key plays the music. Sounds can bleed into each other and dense passages split less cleanly than hand-made keysounds. Takes about 2× the song’s length per SP chart, 6× per DP chart.")
            }
            Toggle(isOn: Binding(get: { s.bga }, set: { v in studio.update { $0.bga = v } })) {
                Label("Background Video", systemImage: "film")
                Text(anyVideo ? "Uses the video as the BGA." : "Available when the source has video.")
            }
            .disabled(!anyVideo)
        }
    }
}

// MARK: - bottom bar

struct QueueBar: View {
    @Environment(Studio.self) private var studio

    var body: some View {
        HStack(spacing: 14) {
            if studio.running, let cur = studio.current {
                Artwork(url: cur.info?.thumb, size: 30, radius: 6, aspect: 16 / 9)
                VStack(alignment: .leading, spacing: 4) {
                    let done = studio.runDone
                    let total = done + 1 + studio.runnable.filter { $0.id != cur.id }.count
                    Text("Song \(done + 1) of \(total) · \(cur.stage?.title ?? "Starting…")")
                        .font(.headline)
                    ProgressView(value: (Double(done) + cur.fraction) / Double(max(1, total)))
                        .progressViewStyle(.linear)
                        .frame(maxWidth: 360)
                }
                Spacer()
                Button("Skip Song") { studio.cancelCurrent() }
                    .help("Cancel this song and continue with the next")
                Button {
                    studio.stop()
                } label: {
                    Label("Stop", systemImage: "stop.fill")
                }
                .keyboardShortcut(".", modifiers: .command)
            } else {
                VStack(alignment: .leading, spacing: 2) {
                    Text(summary).font(.headline)
                    if studio.engine.state == .loading || studio.engine.state == .stopped {
                        EngineLoading()
                    } else {
                        Text(detail).font(.subheadline).foregroundStyle(.secondary)
                    }
                }
                Spacer()
                Button {
                    studio.start()
                } label: {
                    Label(studio.runnable.count > 1 ? "Generate All" : "Generate", systemImage: "sparkles")
                        .padding(.horizontal, 8)
                }
                .buttonStyle(.borderedProminent)
                .keyboardShortcut(.return, modifiers: .command)
                .disabled(!studio.canStart)
            }
        }
        .controlSize(.large)
        .padding(.horizontal, 20)
        .padding(.vertical, 12)
        .background(.bar)
        .overlay(alignment: .top) { Divider() }
    }

    private var summary: String {
        let r = studio.runnable
        if r.isEmpty {
            return studio.queue.allSatisfy(\.status.isFinished) ? "All Done" : "Nothing Ready"
        }
        let charts = r.reduce(0) { $0 + $1.settings.charts.count }
        return "\(r.count) \(r.count == 1 ? "song" : "songs") · \(charts) \(charts == 1 ? "chart" : "charts")"
    }

    private var detail: String {
        let r = studio.runnable
        if studio.engine.state != .ready { return "Waiting for the models to load" }
        let reading = studio.queue.filter(\.inspecting).count
        let noLevel = studio.waiting.filter { !$0.inspecting && $0.settings.charts.isEmpty }.count
        var parts: [String] = []
        let total = r.reduce(0.0) { $0 + min(300, $1.info?.duration ?? 0) }
        if total > 0 { parts.append("\(total.clock) of audio") }
        if r.contains(where: \.settings.keysounds) { parts.append("with keysounds") }
        if reading > 0 { parts.append("reading \(reading)…") }
        if noLevel > 0 { parts.append("\(noLevel) need a level") }
        return parts.isEmpty ? "Add songs to get started" : parts.joined(separator: " · ")
    }
}

// MARK: - layout helper

struct FlowLayout: Layout {
    var spacing: CGFloat = 6

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let w = proposal.width ?? 600
        var x: CGFloat = 0, y: CGFloat = 0, rowH: CGFloat = 0, maxX: CGFloat = 0
        for v in subviews {
            let s = v.sizeThatFits(.unspecified)
            if x > 0 && x + s.width > w { x = 0; y += rowH + spacing; rowH = 0 }
            x += s.width + spacing
            maxX = max(maxX, x - spacing)
            rowH = max(rowH, s.height)
        }
        return CGSize(width: maxX, height: y + rowH)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        var x = bounds.minX, y = bounds.minY, rowH: CGFloat = 0
        for v in subviews {
            let s = v.sizeThatFits(.unspecified)
            if x > bounds.minX && x + s.width > bounds.maxX { x = bounds.minX; y += rowH + spacing; rowH = 0 }
            v.place(at: CGPoint(x: x, y: y), proposal: .unspecified)
            x += s.width + spacing
            rowH = max(rowH, s.height)
        }
    }
}
