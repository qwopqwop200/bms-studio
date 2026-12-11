#!/bin/bash
# Build "BMS Studio.app" (release, engine bundled in Resources/engine) next to this folder
set -e
cd "$(dirname "$0")"
swift build -c release
APP="../BMS Studio.app"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp .build/release/BMSStudio "$APP/Contents/MacOS/BMSStudio"
strip -S -x "$APP/Contents/MacOS/BMSStudio"          # no debug map / build paths in the shipped binary
ENGINE_DIR="${ENGINE_DIR:-../engine}"
if [ -n "$ENGINE_DIR" ]; then                         # bundle the Python engine (Resources/engine/server.py)
  rsync -a --exclude __pycache__ --exclude '*.pyc' --exclude .DS_Store "$ENGINE_DIR/" "$APP/Contents/Resources/engine/"
fi
[ -f AppIcon.icns ] && cp AppIcon.icns "$APP/Contents/Resources/AppIcon.icns"
cat > "$APP/Contents/Info.plist" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleName</key><string>BMS Studio</string>
<key>CFBundleDisplayName</key><string>BMS Studio</string>
<key>CFBundleIdentifier</key><string>local.bmsstudio.app</string>
<key>CFBundleExecutable</key><string>BMSStudio</string>
<key>CFBundleIconFile</key><string>AppIcon</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>1.0</string>
<key>CFBundleVersion</key><string>1</string>
<key>LSMinimumSystemVersion</key><string>26.0</string>
<key>LSApplicationCategoryType</key><string>public.app-category.music</string>
<key>NSHighResolutionCapable</key><true/>
<key>CFBundleDocumentTypes</key><array><dict>
<key>CFBundleTypeName</key><string>Audio or Video</string>
<key>CFBundleTypeRole</key><string>Viewer</string>
<key>LSHandlerRank</key><string>Alternate</string>
<key>LSItemContentTypes</key><array><string>public.audio</string><string>public.movie</string><string>public.folder</string></array>
</dict></array>
</dict></plist>
PL
codesign --force -s - "$APP" >/dev/null 2>&1 || true
echo "built $APP"
