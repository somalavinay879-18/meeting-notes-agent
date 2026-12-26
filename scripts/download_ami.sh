#!/usr/bin/env bash
# Download the AMI Meeting Corpus manual annotations (about 23 MB, CC BY 4.0)
# and unpack the parts this project uses into data/ami/.
set -euo pipefail
URL="https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip"
mkdir -p data/ami
cd data
[ -f ami_manual.zip ] || curl -L -o ami_manual.zip "$URL"
unzip -q -o ami_manual.zip 'words/*' 'abstractive/*' -d ami
echo "Meetings with a human summary: $(ls ami/abstractive/*.abssumm.xml | wc -l)"
