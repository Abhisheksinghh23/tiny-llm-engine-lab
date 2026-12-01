#!/bin/sh
set -e
cd "$(dirname "$0")"
ESB=$(npm root -g)/tsx/node_modules/esbuild/bin/esbuild
rm -rf dist && mkdir -p dist
$ESB src/main.ts --bundle --minify --target=es2022 --outfile=dist/main.js
$ESB src/worker.ts --bundle --minify --target=es2022 --outfile=dist/worker.js
cp index.html style.css dist/
