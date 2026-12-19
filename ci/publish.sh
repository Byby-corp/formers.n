#!/usr/bin/env bash
set -euo pipefail

tag="${RELEASE_VERSION:?Missing Nimble version}"
[[ "$tag" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || exit 1
image="ghcr.io/${GITHUB_REPOSITORY,,}"

# Keep already published versions immutable, including on later pushes to main.
if gh release view "$tag" --repo "$GITHUB_REPOSITORY" >/dev/null 2>&1; then
    echo "Version $tag is already published."
    exit 0
fi

for target in linux-x86_64 macos-x86_64 macos-arm64 nimble; do
    test -s "dist/formers.n-$tag-$target.tar.gz"
done
(cd dist && sha256sum ./*.tar.gz > SHA256SUMS)
mkdir dist/linux
tar -xzf dist/*-linux-x86_64.tar.gz -C dist/linux --strip-components=1
docker build -f ci/Dockerfile -t "$image:$tag" \
    --label "org.opencontainers.image.revision=$GITHUB_SHA" \
    --label "org.opencontainers.image.version=$tag" \
    --label "org.opencontainers.image.title=$tag" dist
docker run --rm "$image:$tag" --help
docker run --rm --entrypoint firlift "$image:$tag" --help
docker run --rm "$image:$tag" --fir-check /opt/formers/examples/model.fir
printf '%s' "$GH_TOKEN" | docker login ghcr.io -u "$GITHUB_ACTOR" --password-stdin
docker push "$image:$tag"

# Finishing an older build must not move latest away from a newer commit.
latest=false
if [[ "$(gh api "repos/$GITHUB_REPOSITORY/commits/main" --jq .sha)" == "$GITHUB_SHA" ]]; then
    docker tag "$image:$tag" "$image:latest"
    docker push "$image:latest"
    latest=true
fi

cat > "$RUNNER_TEMP/notes.md" <<EOF
- Native bundles include \`formers-cli\`, \`firlift\` and a small FIR example. Model weights are separate.
- Run \`docker run --rm $image:$tag --help\` to check the Linux container.
- To build from source, unpack the \`-nimble.tar.gz\` archive and run \`nimble install\` inside it.
- Verify the downloads using \`SHA256SUMS\`.
EOF

gh release create "$tag" dist/*.tar.gz dist/SHA256SUMS \
    --repo "$GITHUB_REPOSITORY" --target "$GITHUB_SHA" --title "$tag" \
    --notes-file "$RUNNER_TEMP/notes.md" --latest="$latest"
