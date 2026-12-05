#!/bin/bash
set -eo pipefail
data=${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/data}
mirror=https://ossci-datasets.s3.amazonaws.com/mnist #the mirror that torchvision uses
mkdir -p "$data"
while read -r name md5; do
  [[ -f "$data/$name" ]] || curl -fsSL -o "$data/$name" "$mirror/$name"
  echo "$md5  $data/$name" | md5sum -c --quiet - #checksums that torchvision publishes
done <<'list'
train-images-idx3-ubyte.gz f68b3c2dcbeaaa9fbdd348bbdeb94873
train-labels-idx1-ubyte.gz d53e105ee54ea40749a09fcbcd1e9432
t10k-images-idx3-ubyte.gz 9fb629c4189551a2d022fa330f9573f3
t10k-labels-idx1-ubyte.gz ec29112dd5afa0611ce80d1b7f02629c
list
echo "mnist ready in $data"
