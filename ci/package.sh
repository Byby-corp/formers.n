#!/usr/bin/env bash
set -euo pipefail

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
nimble_cmd=(nimble --legacy -y --nimbleDir:"$work/nimble")
version=$("${nimble_cmd[@]}" dump --json | python3 -c 'import json,sys; print(json.load(sys.stdin)["version"])')
if [[ ! "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ || "${RELEASE_VERSION:-$version}" != "$version" ]]; then
    echo "Set the workflow run-name to the numeric version in the Nimble manifest." >&2
    exit 1
fi
case "$(uname -s)-$(uname -m)" in
    Linux-x86_64) target=linux-x86_64 ;;
    Darwin-x86_64) target=macos-x86_64 ;;
    Darwin-arm64) target=macos-arm64 ;;
    *) echo "Unsupported platform" >&2; exit 1 ;;
esac

name="formers.n-$version"
src="$work/$name-nimble"
native="$work/$name-$target"
mkdir -p dist "$native" "$src"
# Build from the same tracked sources that ship in the Nimble archive.
git archive HEAD -- . ':!ci' ':!.github' | tar -xf - -C "$src"
printf 'Based on https://github.com/byby-corp/formers.n\nVersion %s\nCommit %s\n' \
    "$version" "$(git rev-parse HEAD)" > "$src/BUILD.txt"
if [[ "$target" == linux-x86_64 ]]; then
    tar -czf "dist/$name-nimble.tar.gz" -C "$work" "$name-nimble"
fi

# Use the published Nimble sources, including the matching BybyLang compiler.
if [[ -z "${NIMFORMERS_DIR:-}" ]]; then
    NIMFORMERS_DIR="$work/nimformers"
    mkdir "$NIMFORMERS_DIR"
    curl -fsSL --retry 3 https://github.com/byby-corp/nimformers-framework/releases/download/2.1.0/nimformers-2.1.0-nimble.tar.gz \
        -o "$work/framework.tar.gz"
    echo "93e88ac62561ade60c275323f226821ef07c984825534546538c0f80b9555bc9  $work/framework.tar.gz" | shasum -a 256 -c -
    tar -xzf "$work/framework.tar.gz" --strip-components=1 -C "$NIMFORMERS_DIR"
fi
make -C "$src" build test FORMERS_NO_ARM64=1 NIMFORMERS_DIR="$NIMFORMERS_DIR"
mkdir -p "$native/bin" "$native/examples"
cp "$src/formers-cli" "$src/firlift/firlift" "$native/bin/"
cp "$src/tests/fixtures/q4_tensor_core_micro/"{model.fir,config.json} "$native/examples/"
cp "$src/LICENSE" "$src/README.md" "$src/BUILD.txt" "$native/"
cp "$NIMFORMERS_DIR/LICENSE" "$native/LICENSE-nimformers"
cp "$NIMFORMERS_DIR/vendor/bybylang/LICENSE" "$native/LICENSE-BybyLang"
"$native/bin/formers-cli" --help
"$native/bin/formers-cli" --fir-check "$native/examples/model.fir"
"$native/bin/firlift" --help
tar -czf "dist/$name-$target.tar.gz" -C "$work" "$name-$target"
