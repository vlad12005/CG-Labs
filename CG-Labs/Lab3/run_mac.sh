#!/bin/zsh
set -e
cd "${0:A:h}"
source "$HOME/VulkanSDK/1.4.321.0/setup-env.sh"
cmake --preset debug
cmake --build build-debug
./build-debug/vulkan-starter-app
