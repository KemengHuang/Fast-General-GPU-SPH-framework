//
// gl_texture.h
// Hybrid_Parallel_SPH
//
// created by ruanjm on 2016/05/01
// Copyright (c) 2016 ruanjm. All rights reserved.
//

#ifndef _GL_TEXTURE_H
#define _GL_TEXTURE_H

#include <vector>
#include <GL\glew.h>
#include "lodepng.h"

#define IMG_RGB			0
#define IMG_RGBA		1
#define IMG_LUM			2

class PNGTexture
{
public:
    PNGTexture() = default;
    PNGTexture(const PNGTexture&) = delete;
    PNGTexture& operator=(const PNGTexture&) = delete;
    ~PNGTexture(){
        release();
    }

    void release(){
        if (texture_)
        {
            glDeleteTextures(1, &texture_);
            texture_ = 0;
        }
        if (data_)
        {
            free(data_);
            data_ = nullptr;
        }
    }

    bool loadPNG(const char *path){
        std::vector<unsigned char> out;
        unsigned int w, h;

        unsigned error = lodepng::decode(out, w, h, path);
        if (error || out.empty())
        {
            printf("can not decode %s\n", path);
            return false;
        }

        x_resolution_ = w;
        y_resolution_ = h;
        size_ = 4 * w * h;
        format_ = IMG_RGBA;

        if (data_) free(data_);
        data_ = (unsigned int*)malloc(size_);
        if (!data_) return false;
        memcpy(data_, out.data(), size_);

        updateTexture();

        free(data_);
        data_ = nullptr;

        return true;
    }

    GLuint get_texture(){
        return texture_;
    }

private:
    void updateTexture(){
        if (texture_) glDeleteTextures(1, &texture_);

        glGenTextures(1, &texture_);
        glBindTexture(GL_TEXTURE_2D, texture_);

        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);

        GLenum fmt = GL_RGBA;
        int size = 4;
        switch (format_) {
        case IMG_RGB:	fmt = GL_RGB; size = 3;			break;
        case IMG_RGBA:	fmt = GL_RGBA; size = 4;		break;
        case IMG_LUM:	fmt = GL_LUMINANCE; size = 1;	break;
        default: break;
        }

        glTexImage2D(GL_TEXTURE_2D, 0, fmt, x_resolution_, y_resolution_, 0, fmt, GL_UNSIGNED_BYTE, data_);
    }

    GLuint texture_ = 0;
    unsigned int x_resolution_ = 0;
    unsigned int y_resolution_ = 0;
    unsigned int size_ = 0;
    unsigned int format_ = IMG_RGBA;
    unsigned int *data_ = nullptr;
};

#endif/*_GL_TEXTURE_H*/
