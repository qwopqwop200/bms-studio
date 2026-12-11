// swift-tools-version:5.10
import PackageDescription

let package = Package(
    name: "BMSStudio",
    platforms: [.macOS("26.0")],
    targets: [
        .executableTarget(name: "BMSStudio", path: "Sources/BMSStudio")
    ]
)
