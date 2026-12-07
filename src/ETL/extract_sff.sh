#!/bin/bash
# extract_sff.sh - A script to extract SFF data
# 
# SYNOPSIS
#   extract_sff.sh SOURCE_DIR
#
# DESCRIPTION
#   Extracts files matching *SFF*.zip to data/raw/ in this repo.
#
# EXAMPLE
#   ./extract_sff.sh ~/data/racingformbook/downloads/SFF
#
# DEPENDENCIES
#   Requires unzip.
#
# ARGUMENTS
#   SOURCE_DIR  path to *SFF*.zip files
#
# EXIT CODES [unimplemented]
#   0   Success
#   1   Missing arguments
#   2   SOURCE_DIR does not exist
#   3   data/raw is not writable
source="$1"
dest="../../data/raw"
for f in $source/*SFF*.zip; do
    unzip -u $f -d $dest
done
