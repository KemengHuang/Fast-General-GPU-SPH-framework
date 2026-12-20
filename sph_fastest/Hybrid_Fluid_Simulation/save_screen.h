//
// save_screen.h
// Heterogeneous_SPH
//
// created by ruanjm on 03/10/15
// Copyright (c) 2015 ruanjm. All right reserved.
//

#ifndef _SAVE_SCREEN_H
#define _SAVE_SCREEN_H

#include <GL/glew.h>
#include <windows.h>
#include <cstdio>
#include <string>
#include <vector>

inline bool WriteBitmapFile(int width, int height, const std::string &file_name,
                            const std::vector<unsigned char> &pixels)
{
    BITMAPFILEHEADER header{};
    header.bfType = 0x4d42;
    header.bfOffBits = sizeof(BITMAPFILEHEADER) + sizeof(BITMAPINFOHEADER);
    header.bfSize = header.bfOffBits + static_cast<DWORD>(pixels.size());

    BITMAPINFOHEADER info{};
    info.biSize = sizeof(info);
    info.biWidth = width;
    info.biHeight = height;
    info.biPlanes = 1;
    info.biBitCount = 24;
    info.biCompression = BI_RGB;
    info.biSizeImage = static_cast<DWORD>(pixels.size());

    FILE *file = std::fopen(file_name.c_str(), "wb");
    if (!file) return false;
    const bool ok = std::fwrite(&header, sizeof(header), 1, file) == 1 &&
                    std::fwrite(&info, sizeof(info), 1, file) == 1 &&
                    std::fwrite(pixels.data(), pixels.size(), 1, file) == 1;
    return std::fclose(file) == 0 && ok;
}

inline void SaveScreenShot(int width, int height, const std::string &file_name)
{
    if (width <= 0 || height <= 0) return;
    // A bottom-up 24-bit BMP uses BGR pixels and four-byte row alignment.
    const size_t stride = (static_cast<size_t>(width) * 3 + 3) & ~size_t(3);
    const size_t max_bytes = MAXDWORD - sizeof(BITMAPFILEHEADER) - sizeof(BITMAPINFOHEADER);
    if (stride > max_bytes / height) return;
    std::vector<unsigned char> pixels(stride * height);
    GLint alignment;
    glGetIntegerv(GL_PACK_ALIGNMENT, &alignment);
    glPixelStorei(GL_PACK_ALIGNMENT, 4);
    glReadPixels(0, 0, width, height, GL_BGR, GL_UNSIGNED_BYTE, pixels.data());
    glPixelStorei(GL_PACK_ALIGNMENT, alignment);

    const size_t slash = file_name.find_last_of("/\\");
    if (slash != std::string::npos && slash > 0)
        CreateDirectoryA(file_name.substr(0, slash).c_str(), nullptr);
    if (!WriteBitmapFile(width, height, file_name + ".bmp", pixels))
        std::fprintf(stderr, "Could not save %s.bmp\n", file_name.c_str());
}

#endif /* _SAVE_SCREEN_H */
