#!/bin/bash
set -euo pipefail

# ===================== Custom Configuration Area (Consistent with packing script, modify as needed) =====================
# 1. Root directory to recursively search for tar files (parent directory of tar packages, will search all subdirectories recursively)
TAR_ROOT_DIR="./work_dirs/Datasets/ManiSoft"
# 2. Number of parallel decompression processes (Recommended same as packing, SSD=12/16, HDD=8, do not set too high to avoid IO overload)
MAX_PROCESSES=1
# 3. Keep tar files after decompression 0=Delete 1=Keep (Important! Keep by default to prevent accidental deletion)
KEEP_TAR_FILE=1
# ======================================================================================================================

# Define global statistical variables
total_tar_num=0
finished_tar_num=0
fail_tar_num=0

# ===================== Core Decompression Function =====================
unpack_tar() {
    local tar_file="$1"
    local tar_dir=$(dirname "${tar_file}")
    local tar_name=$(basename "${tar_file}")

    # Core logic: cd to the directory where the tar package is located to perform decompression and ensure correct path restoration
    cd "${tar_dir}" && tar xvf "${tar_name}"
    local unpack_status=$?

    if [ ${unpack_status} -eq 0 ]; then
        # Count +1 for successful decompression
        finished_tar_num=$((finished_tar_num+1))
        local progress_percent=$(( finished_tar_num * 100 / total_tar_num ))
        echo -e "\rDecompression progress: [${finished_tar_num}/${total_tar_num}] ${progress_percent}% | Success: ${tar_file}"
        
        # Delete tar package after successful decompression if configured
        if [ ${KEEP_TAR_FILE} -eq 0 ]; then
            rm -f "${tar_file}"
        fi
    else
        # Count +1 for failed decompression
        fail_tar_num=$((fail_tar_num+1))
        echo -e "\nDecompression failed: ${tar_file}"
    fi
}

# ===================== Step 1: Recursively find all tar packages and pre-count =====================
echo -e "Start recursively searching for all .tar files under [${TAR_ROOT_DIR}]..."
# Recursively find all .tar files, sort by path, compatible with all path formats
tar_files=()
while IFS= read -r file; do
    tar_files+=("$file")
done < <(find "${TAR_ROOT_DIR}" -type f -name "*.tar" | sort)

# Count total number
total_tar_num=${#tar_files[@]}
if [ ${total_tar_num} -eq 0 ]; then
    echo -e "No .tar files found, script exit!"
    exit 0
fi

echo -e "Search completed, total [${total_tar_num}] tar files found"
echo -e "Start multi-process parallel decompression, process count: ${MAX_PROCESSES} | Keep tar files after decompression: $( [ ${KEEP_TAR_FILE} -eq 1 ] && echo "Yes" || echo "No" )"
echo -e "==================================================\n"

# ===================== Step 2: Multi-process parallel decompression + process limit =====================
for tar_file in "${tar_files[@]}"; do
    # Execute decompression function in background parallel
    unpack_tar "${tar_file}" &

    # Core rate limit: Wait for any background process to complete when the process count reaches the upper limit
    while (( $(jobs -p | wc -l) >= MAX_PROCESSES )); do
        wait -n
    done
done

# ===================== Final step: Wait for all background decompression processes to complete =====================
echo -e "\n\nWaiting for all remaining decompression processes to complete... (Remaining: $(jobs -p | wc -l) )"
wait

# ===================== Final decompression completion summary =====================
echo -e "\n=================================================="
echo -e "All decompression tasks completed"
echo -e "Decompression statistics: Total=${total_tar_num} | Success=${finished_tar_num} | Failed=${fail_tar_num}"
echo -e "Decompressed files have been restored according to the original directory structure, no manual path adjustment required!"
echo -e "=================================================="