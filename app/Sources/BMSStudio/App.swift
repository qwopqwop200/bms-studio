import SwiftUI
import AppKit

final class AppDelegate: NSObject, NSApplicationDelegate {
    var onQuit: (() -> Void)?
    var onOpen: (([URL]) -> Void)?
    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        NSApp.activate()
    }
    func applicationWillTerminate(_ notification: Notification) { onQuit?() }
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
    func application(_ application: NSApplication, open urls: [URL]) { onOpen?(urls) }
}

@main
struct BMSStudioApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @State private var studio = Studio()

    var body: some Scene {
        Window("BMS Studio", id: "main") {
            ContentView()
                .environment(studio)
                .frame(minWidth: 920, minHeight: 640)
                .onAppear {
                    studio.engine.start()
                    delegate.onQuit = { [studio] in MainActor.assumeIsolated { studio.engine.shutdown() } }
                    delegate.onOpen = { [studio] urls in MainActor.assumeIsolated { studio.addURLs(urls) } }
                }
        }
        .defaultSize(width: 1120, height: 780)
        .commands { StudioCommands(studio: studio) }

        Settings {
            SettingsView()
                .environment(studio)
        }
    }
}

struct StudioCommands: Commands {
    let studio: Studio

    var body: some Commands {
        CommandGroup(replacing: .newItem) {
            Button("Add Songs or Videos…") { studio.openFiles() }
                .keyboardShortcut("o")
            Button("Paste YouTube Links") { studio.pasteLinks() }
                .keyboardShortcut("v", modifiers: [.command, .shift])
        }
        CommandGroup(after: .pasteboard) {
            Button("Select All Waiting Songs") {
                studio.selection = Set(studio.waiting.map { .queue($0.id) })
            }
            .keyboardShortcut("a", modifiers: [.command, .option])
        }
        CommandMenu("Queue") {
            Button(studio.runnable.count > 1 ? "Generate All" : "Generate") { studio.start() }
                .keyboardShortcut(.return, modifiers: .command)
                .disabled(!studio.canStart)
            Button("Skip Current Song") { studio.cancelCurrent() }
                .disabled(studio.currentID == nil)
            Button("Stop Queue") { studio.stop() }
                .keyboardShortcut(".", modifiers: .command)
                .disabled(!studio.running)
            Divider()
            Button("Try Again") { studio.retry(Set(studio.selectedQueue.map(\.id))) }
                .disabled(!studio.selectedQueue.contains { if case .failed = $0.status { true } else { $0.status == .cancelled } })
            Button("Remove from Queue") { studio.removeSelected() }
                .keyboardShortcut(.delete, modifiers: .command)
                .disabled(studio.selection.isEmpty)
            Button("Clear Finished Songs") { studio.clearFinished() }
                .disabled(!studio.queue.contains { $0.status.isFinished })
            Divider()
            Button("Choose Output Folder…") { studio.chooseOutput() }
            Button("Restart Engine") { studio.engine.restart() }
                .disabled(studio.running)
        }
    }
}
