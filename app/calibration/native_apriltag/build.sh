#!/bin/sh
set -eu
cd "$(dirname "$0")"
# 先写临时文件，避免覆盖正在使用的动态库。
g++ -O3 -std=c++17 -fPIC -shared -Wl,-Bsymbolic \
  apriltag_quad_thresh.cpp zmaxheap.cpp -o libexact_apriltag.new.so \
  $(pkg-config --cflags --libs opencv4)
mv libexact_apriltag.new.so libexact_apriltag.so
g++ -O3 -std=c++17 -fPIC -shared remap.cpp -o libexact_remap.new.so \
  $(pkg-config --cflags --libs opencv4)
mv libexact_remap.new.so libexact_remap.so
