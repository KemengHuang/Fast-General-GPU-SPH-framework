//
// screenshot.cpp
//

#include "render/screenshot.h"

#include <windows.h>
#include <GL/gl.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

bool WriteBitmapFile(int width, int height, const std::string &file_name, unsigned char *bitmapData)
{
    if (width <= 0 || height == 0 || !bitmapData) return false;

    const int abs_height = abs(height);
    const int tight_row_bytes = width * 3;
    const int padded_row_bytes = (tight_row_bytes + 3) & ~3;
    const int padded_image_bytes = padded_row_bytes * abs_height;

    BITMAPFILEHEADER bitmapFileHeader;
    memset(&bitmapFileHeader, 0, sizeof(BITMAPFILEHEADER));
    bitmapFileHeader.bfType = 0x4d42;   // BM
    bitmapFileHeader.bfOffBits = sizeof(BITMAPFILEHEADER) + sizeof(BITMAPINFOHEADER);
    bitmapFileHeader.bfSize = bitmapFileHeader.bfOffBits + padded_image_bytes;

    BITMAPINFOHEADER bitmapInfoHeader;
    memset(&bitmapInfoHeader, 0, sizeof(BITMAPINFOHEADER));
    bitmapInfoHeader.biSize = sizeof(BITMAPINFOHEADER);
    bitmapInfoHeader.biWidth = width;
    bitmapInfoHeader.biHeight = height;
    bitmapInfoHeader.biPlanes = 1;
    bitmapInfoHeader.biBitCount = 24;
    bitmapInfoHeader.biCompression = BI_RGB;
    bitmapInfoHeader.biSizeImage = padded_image_bytes;

    const int tight_total_bytes = tight_row_bytes * abs_height;
    for (int imageIdx = 0; imageIdx < tight_total_bytes; imageIdx += 3)
    {
        const unsigned char tempRGB = bitmapData[imageIdx];
        bitmapData[imageIdx] = bitmapData[imageIdx + 2];
        bitmapData[imageIdx + 2] = tempRGB;
    }

    FILE *filePtr = fopen(file_name.c_str(), "wb");
    if (NULL == filePtr)
    {
        return false;
    }

    fwrite(&bitmapFileHeader, sizeof(BITMAPFILEHEADER), 1, filePtr);
    fwrite(&bitmapInfoHeader, sizeof(BITMAPINFOHEADER), 1, filePtr);
    const unsigned char pad[3] = {0, 0, 0};
    const int pad_bytes = padded_row_bytes - tight_row_bytes;
    for (int row = 0; row < abs_height; ++row)
    {
        fwrite(bitmapData + static_cast<size_t>(row) * tight_row_bytes,
               1, tight_row_bytes, filePtr);
        if (pad_bytes > 0)
        {
            fwrite(pad, 1, pad_bytes, filePtr);
        }
    }

    fclose(filePtr);
    return true;
}

void SaveScreenShot(int width, int height, const std::string &file_name)
{
    if (width <= 0 || height <= 0) return;

    const size_t data_len = static_cast<size_t>(height) * static_cast<size_t>(width) * 3;
    void *screen_data = malloc(data_len);
    if (!screen_data) return;
    memset(screen_data, 0, data_len);

    GLint prev_alignment = 4;
    glGetIntegerv(GL_PACK_ALIGNMENT, &prev_alignment);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, width, height, GL_RGB, GL_UNSIGNED_BYTE, screen_data);
    glPixelStorei(GL_PACK_ALIGNMENT, prev_alignment);

    // Ensure the output directory exists (fails harmlessly if it already does).
    const size_t slash_pos = file_name.find_last_of("/\\");
    if (slash_pos != std::string::npos)
    {
        const std::string dir = file_name.substr(0, slash_pos);
        if (!dir.empty()) CreateDirectoryA(dir.c_str(), NULL);
    }

    WriteBitmapFile(width, height, file_name + ".bmp", (unsigned char*)screen_data);

    free(screen_data);
}
