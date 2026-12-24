#!/bin/bash
set -euo pipefail
export PATH=$HOME/.cargo/bin:$PATH
SDK=$HOME/Android/Sdk; BT=$SDK/build-tools/36.0.0; AJ=$SDK/platforms/android-35/android.jar
ROOT=/workspace/pbr-visualizer-wgpu-v7
cd $ROOT/rust && cargo test 2>&1 | grep -E 'test result|panicked'
cargo build --release --target aarch64-linux-android
OUT=$ROOT/apk-build; rm -rf $OUT; mkdir -p $OUT/lib/arm64-v8a $OUT/classes
cp target/aarch64-linux-android/release/libpbrviz.so $OUT/lib/arm64-v8a/
cd $ROOT/android
javac -source 8 -target 8 -bootclasspath $AJ -d $OUT/classes $(find src -name '*.java') 2>&1 | grep -v 'bootstrap class path' || true
$BT/d8 --min-api 26 --lib $AJ --output $OUT $(find $OUT/classes -name '*.class')
$BT/aapt2 link -o $OUT/base.apk -I $AJ --manifest AndroidManifest.xml --min-sdk-version 26 --target-sdk-version 35
cd $OUT && cp base.apk unsigned.apk && zip -q -r unsigned.apk classes.dex lib
KS=$ROOT/pbrviz-release.keystore
[ -f $KS ] || keytool -genkeypair -keystore $KS -alias pbrviz -keyalg RSA -keysize 2048 -validity 10000 -storepass pbrviz123 -keypass pbrviz123 -dname "CN=PBR Visualizer" >/dev/null 2>&1
$BT/zipalign -f -p 4 unsigned.apk aligned.apk
$BT/apksigner sign --ks $KS --ks-pass pass:pbrviz123 --out $ROOT/../pbr-visualizer-wgpu-v10.apk aligned.apk
$BT/apksigner verify --verbose --print-certs $ROOT/../pbr-visualizer-wgpu-v10.apk | head -5
unzip -l $ROOT/../pbr-visualizer-wgpu-v10.apk
ls -la $ROOT/../pbr-visualizer-wgpu-v10.apk
