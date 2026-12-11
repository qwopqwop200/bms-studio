import SwiftUI

struct ProgressPanel: View {
    @Environment(Studio.self) private var studio
    let item: QueueItem

    var body: some View {
        TimelineView(.periodic(from: .now, by: 1)) { ctx in
            let elapsed = ctx.date.timeIntervalSince(item.startedAt ?? ctx.date)
            VStack(spacing: 26) {
                Artwork(url: item.info?.thumb, size: 150, radius: 14, aspect: 16 / 9)
                    .shadow(color: .black.opacity(0.15), radius: 12, y: 6)
                VStack(spacing: 6) {
                    Text(item.displayTitle)
                        .font(.title2.weight(.semibold))
                        .lineLimit(1)
                    Text(item.settings.sortedCharts.map { "\($0.mode.rawValue) \(Symbols.of($0.table))\($0.level)" }
                        .joined(separator: " · "))
                        .foregroundStyle(.secondary)
                }
                VStack(alignment: .leading, spacing: 8) {
                    ProgressView(value: item.fraction)
                        .progressViewStyle(.linear)
                    HStack {
                        Text(item.stage?.title ?? "Starting…")
                        Text("\(Int((item.fraction * 100).rounded()))%")
                            .monospacedDigit()
                            .foregroundStyle(.secondary)
                        Spacer()
                        Text(eta(elapsed: elapsed, fraction: item.fraction))
                            .monospacedDigit()
                            .foregroundStyle(.secondary)
                    }
                    .font(.callout)
                }
                .frame(width: 440)
                StageList(item: item)
                    .frame(width: 440)
                Button("Cancel This Song", role: .cancel) { studio.cancelCurrent() }
                    .controlSize(.large)
            }
            .padding(40)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .navigationTitle(item.displayTitle)
    }

    private func eta(elapsed: TimeInterval, fraction: Double) -> String {
        guard fraction > 0.04, elapsed > 3 else { return "Elapsed \(elapsed.clock)" }
        return "About \((elapsed / fraction * (1 - fraction)).clock) left"
    }
}

struct StageList: View {
    let item: QueueItem

    var body: some View {
        let stages = Stage.allCases.filter { s in
            (s != .download || item.isURL) && (s != .keysounds || item.settings.keysounds)
        }
        let cur = item.stage.flatMap { stages.firstIndex(of: $0) } ?? -1
        VStack(alignment: .leading, spacing: 10) {
            ForEach(Array(stages.enumerated()), id: \.element) { idx, s in
                let active = item.stage == s
                let done = !active && (item.stagesSeen.contains(s) || idx < cur)
                HStack(spacing: 10) {
                    ZStack {
                        if done {
                            Image(systemName: "checkmark.circle.fill").foregroundStyle(.green)
                        } else if active {
                            ProgressView().controlSize(.small)
                        } else {
                            Image(systemName: s.symbol).foregroundStyle(.tertiary)
                        }
                    }
                    .frame(width: 18)
                    Text(s.title)
                        .foregroundStyle(active ? .primary : (done ? .secondary : .tertiary))
                        .fontWeight(active ? .semibold : .regular)
                    if active && !item.stageDetail.isEmpty {
                        Text(item.stageDetail).font(.callout).foregroundStyle(.secondary).lineLimit(1)
                    }
                    Spacer()
                    if active {
                        Text("\(Int((item.stageFraction * 100).rounded()))%")
                            .font(.callout.monospacedDigit())
                            .foregroundStyle(.secondary)
                    }
                }
            }
        }
        .padding(16)
        .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
    }
}

struct ResultView: View {
    @Environment(Studio.self) private var studio
    let result: SongResult

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 26) {
                HStack(alignment: .bottom, spacing: 22) {
                    Artwork(url: result.artwork, size: 150, radius: 14, aspect: 4 / 3)
                        .shadow(color: .black.opacity(0.15), radius: 12, y: 6)
                    VStack(alignment: .leading, spacing: 8) {
                        Label("\(result.charts.count) \(result.charts.count == 1 ? "Chart" : "Charts") Ready",
                              systemImage: "checkmark.circle.fill")
                            .font(.headline)
                            .foregroundStyle(.green)
                        Text(result.title)
                            .font(.largeTitle.weight(.bold))
                            .lineLimit(2)
                        if !result.artist.isEmpty {
                            Text(result.artist).font(.title3).foregroundStyle(.secondary).lineLimit(1)
                        }
                        HStack(spacing: 6) {
                            Chip(text: result.duration.clock, symbol: "clock")
                        }
                    }
                }

                VStack(spacing: 0) {
                    ForEach(Array(result.charts.enumerated()), id: \.element.id) { i, c in
                        if i > 0 { Divider().padding(.leading, 16) }
                        ChartRow(chart: c)
                    }
                }
                .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 14, style: .continuous))

                HStack(spacing: 10) {
                    Button {
                        studio.reveal(result.charts.first?.bms ?? result.folder)
                    } label: {
                        Label("Show in Finder", systemImage: "folder")
                    }
                    .buttonStyle(.borderedProminent)
                    .keyboardShortcut("r", modifiers: [.command, .shift])
                }
                .controlSize(.large)

                Text(result.folder.path.replacingOccurrences(of: NSHomeDirectory(), with: "~"))
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .textSelection(.enabled)
            }
            .padding(32)
            .frame(maxWidth: 780, alignment: .leading)
            .frame(maxWidth: .infinity)
        }
        .navigationTitle(result.title)
    }
}

struct ChartRow: View {
    let chart: ChartResult

    var body: some View {
        HStack(spacing: 16) {
            VStack(alignment: .leading, spacing: 2) {
                Text(chart.label)
                    .font(.title3.weight(.semibold))
                Text(chart.table).font(.subheadline).foregroundStyle(.secondary)
            }
            .frame(width: 120, alignment: .leading)
            stat("Notes", "\(chart.notes)")
            stat("Measured", chart.measuredLabel.map { "\(chart.symbol)\($0)" } ?? "–",
                 help: chart.measuredLevel.map { String(format: "score %.2f, target %.2f", $0, chart.targetScore) })
            stat("BPM", chart.bpm.formatted(.number.precision(.fractionLength(0...2))),
                 help: chart.bpmChanges > 0 ? "\(chart.bpmChanges) tempo changes" : "constant tempo")
            stat("Gimmicks", chart.gimmicks + chart.stops > 0 ? "\(chart.gimmicks + chart.stops)" : "–",
                 help: chart.stops > 0 ? "\(chart.stops) stops" : nil)
            if chart.sounds > 0 { stat("Sounds", "\(chart.sounds)") }
            Spacer()
            Button("Open") { NSWorkspace.shared.open(chart.bms) }
                .help("Open the BMS with its default app")
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
    }

    private func stat(_ t: String, _ v: String, help: String? = nil) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(t).font(.subheadline).foregroundStyle(.secondary)
            Text(v).font(.body.weight(.semibold).monospacedDigit())
        }
        .frame(minWidth: 64, alignment: .leading)
        .help(help ?? "")
    }
}

struct SettingsView: View {
    @Environment(Studio.self) private var studio
    @AppStorage("pythonPath") private var python = ""
    @AppStorage("serverPath") private var server = ""

    var body: some View {
        Form {
            Section("Engine") {
                TextField("Python", text: $python, prompt: Text("Automatic"))
                TextField("Engine Script", text: $server, prompt: Text("Built-in"))
                LabeledContent("Backend", value: "MLX on Apple GPU · fp32, no quantization")
                Button("Restart Engine") { studio.engine.restart() }
            }
            Section("Output") {
                LabeledContent("Save To") {
                    HStack {
                        Text(studio.outputFolder.path.replacingOccurrences(of: NSHomeDirectory(), with: "~"))
                            .foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
                        Button("Change…") { studio.chooseOutput() }
                    }
                }
            }
        }
        .formStyle(.grouped)
        .frame(width: 520)
        .fixedSize(horizontal: false, vertical: true)
    }
}
