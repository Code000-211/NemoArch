#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
rad=$(cd "${1:?usage: bash install.sh /path/to/clean/radiance}" && pwd)
[[ -f "$rad/arch/CMakeLists.txt" && -d "$rad/core" ]] || { echo 'Not a Radiance source tree' >&2; exit 1; }
[[ ! -e "$rad/arch/nemochonk" && ! -L "$rad/arch/nemochonk" ]] || { echo 'Refusing to overwrite an existing architecture' >&2; exit 1; }
cd "$rad"
git apply --check "$src/radiance-tests.patch"
cp -R "$src/arch/nemochonk" arch/
git apply "$src/radiance-tests.patch"
