//
// sph_particle.cpp
// Hybrid_Parallel_SPH
//
// created by kmhuang and ruanjm on 2018/09/01
// Copyright (c) 2019 kmhuang and ruanjm. All rights reserved.
//

#include "particle/particle_buffer.h"

namespace sph
{

/****************************** Tools ******************************/

template<typename T>
inline void swap(T &a, T &b)
{
    T temp = a;
    a = b;
    b = temp;
}

template<typename T>
inline void reallocDeviceBuffer(T *&p, unsigned int old_nump, unsigned int new_nump)
{
    T *temp;
    CUDA_SAFE_CALL(cudaMalloc(&temp, new_nump * sizeof(T)));
    CUDA_SAFE_CALL(cudaMemcpy(temp, p, old_nump * sizeof(T), cudaMemcpyDeviceToDevice));
    CUDA_SAFE_CALL(cudaFree(p));
    p = temp;
}

template<typename T>
inline void reallocHostPinnedBuffer(T *&p, unsigned int old_nump, unsigned int new_nump)
{
    T *temp;
    CUDA_SAFE_CALL(cudaMallocHost(&temp, new_nump * sizeof(T)));
    std::memcpy(temp, p, old_nump * sizeof(T));
    CUDA_SAFE_CALL(cudaFreeHost(p));
    p = temp;
}

template<typename T>
inline void reallocHostPageableBuffer(T *&p, unsigned int old_nump, unsigned int new_nump)
{
    T *temp;
    temp = new T[new_nump];
    std::memcpy(temp, p, old_nump * sizeof(T));
    delete[]p;
    p = temp;
}

/****************************** Interface ******************************/

/****************************** ParticleBufferObject ******************************/
ParticleBufferObject::ParticleBufferObject()
{

}

ParticleBufferObject::ParticleBufferObject(unsigned int cap, BufferType type)
{
    allocate(cap, type);
}

ParticleBufferObject::~ParticleBufferObject()
{
    this->free();
}

void ParticleBufferObject::allocate(unsigned int nump, BufferType type)
{
    if (kBuffTypeNone != type_ || nump == 0) return;

    capacity_ = nump;
    type_ = type;

    if (kBuffTypeDevice == type)
    {
        CUDA_SAFE_CALL(cudaMalloc(&buff_list_.position_d, nump * sizeof(float4)));
        CUDA_SAFE_CALL(cudaMalloc(&buff_list_.velocity, nump * sizeof(float3)));
        CUDA_SAFE_CALL(cudaMalloc(&buff_list_.acceleration, nump * sizeof(float3)));
        CUDA_SAFE_CALL(cudaMalloc(&buff_list_.evaluated_velocity, nump * sizeof(float4)));
#if !GSPH_HEADLESS
        CUDA_SAFE_CALL(cudaMalloc(&buff_list_.final_position, nump * sizeof(float3)));
        CUDA_SAFE_CALL(cudaMalloc(&buff_list_.color, nump * sizeof(unsigned int)));
#endif
    }
    if (kBuffTypeHostPinned == type)
    {
        CUDA_SAFE_CALL(cudaMallocHost(&buff_list_.position_d, nump * sizeof(float4)));
        CUDA_SAFE_CALL(cudaMallocHost(&buff_list_.velocity, nump * sizeof(float3)));
#if !GSPH_HEADLESS
        CUDA_SAFE_CALL(cudaMallocHost(&buff_list_.final_position, nump * sizeof(float3)));
        CUDA_SAFE_CALL(cudaMallocHost(&buff_list_.color, nump * sizeof(unsigned int)));
#endif
    }
    if (kBuffTypeHostPageable == type)
    {
        buff_list_.position_d = new float4[nump];
        buff_list_.velocity = new float3[nump];
#if !GSPH_HEADLESS
        buff_list_.final_position = new float3[nump];
        buff_list_.color = new unsigned int[nump];
#endif
    }
}

void ParticleBufferObject::allocateSubBuffer(const ParticleBufferObject* base_buffer)
{
    if (kBuffTypeNone != type_ || !base_buffer) return;

    capacity_ = base_buffer->capacity_;
    type_ = base_buffer->type_;
    base_buffer_ = base_buffer;

    if (kBuffTypeDevice == type_)
    {
        CUDA_SAFE_CALL(cudaMalloc(&buff_list_.position_d, capacity_ * sizeof(float4)));
        CUDA_SAFE_CALL(cudaMalloc(&buff_list_.velocity, capacity_ * sizeof(float3)));
        CUDA_SAFE_CALL(cudaMalloc(&buff_list_.evaluated_velocity, capacity_ * sizeof(float4)));

        // Shared single-instance fields (not carried across the physical counting sort).
        buff_list_.acceleration = base_buffer->buff_list_.acceleration;
        buff_list_.final_position = base_buffer->buff_list_.final_position;
        buff_list_.color = base_buffer->buff_list_.color;
    }
    if (kBuffTypeHostPinned == type_)
    {
        CUDA_SAFE_CALL(cudaMallocHost(&buff_list_.position_d, capacity_ * sizeof(float4)));
        CUDA_SAFE_CALL(cudaMallocHost(&buff_list_.velocity, capacity_ * sizeof(float3)));
        buff_list_.final_position = base_buffer->buff_list_.final_position;
        buff_list_.color = base_buffer->buff_list_.color;
    }
    if (kBuffTypeHostPageable == type_)
    {
        buff_list_.position_d = new float4[capacity_];
        buff_list_.velocity = new float3[capacity_];
        buff_list_.acceleration = base_buffer->buff_list_.acceleration;
        buff_list_.final_position = base_buffer->buff_list_.final_position;
        buff_list_.color = base_buffer->buff_list_.color;
    }
}

void ParticleBufferObject::reallocate(unsigned int new_nump)
{
    if (new_nump <= capacity_ || kBuffTypeNone == type_) return;

    if (kBuffTypeDevice == type_)
    {
        reallocDeviceBuffer(buff_list_.position_d, capacity_, new_nump);
        reallocDeviceBuffer(buff_list_.velocity, capacity_, new_nump);
        reallocDeviceBuffer(buff_list_.evaluated_velocity, capacity_, new_nump);

        if (base_buffer_)
        {
            buff_list_.acceleration = base_buffer_->buff_list_.acceleration;
            buff_list_.final_position = base_buffer_->buff_list_.final_position;
            buff_list_.color = base_buffer_->buff_list_.color;
        }
        else
        {
            reallocDeviceBuffer(buff_list_.acceleration, capacity_, new_nump);
#if !GSPH_HEADLESS
            reallocDeviceBuffer(buff_list_.final_position, capacity_, new_nump);
            reallocDeviceBuffer(buff_list_.color, capacity_, new_nump);
#endif
        }
    }
    if (kBuffTypeHostPinned == type_)
    {
        reallocHostPinnedBuffer(buff_list_.position_d, capacity_, new_nump);
        reallocHostPinnedBuffer(buff_list_.velocity, capacity_, new_nump);

        if (base_buffer_)
        {
            buff_list_.final_position = base_buffer_->buff_list_.final_position;
            buff_list_.color = base_buffer_->buff_list_.color;
        }
        else
        {
#if !GSPH_HEADLESS
            reallocHostPinnedBuffer(buff_list_.final_position, capacity_, new_nump);
            reallocHostPinnedBuffer(buff_list_.color, capacity_, new_nump);
#endif
        }
    }
    if (kBuffTypeHostPageable == type_)
    {
        reallocHostPageableBuffer(buff_list_.position_d, capacity_, new_nump);
        reallocHostPageableBuffer(buff_list_.velocity, capacity_, new_nump);

        if (base_buffer_)
        {
            buff_list_.acceleration = base_buffer_->buff_list_.acceleration;
            buff_list_.final_position = base_buffer_->buff_list_.final_position;
            buff_list_.color = base_buffer_->buff_list_.color;
        }
        else
        {
#if !GSPH_HEADLESS
            reallocHostPageableBuffer(buff_list_.final_position, capacity_, new_nump);
            reallocHostPageableBuffer(buff_list_.color, capacity_, new_nump);
#endif
        }
    }

    capacity_ = new_nump;
}

void ParticleBufferObject::free()
{
    if (kBuffTypeDevice == type_)
    {
        if (buff_list_.position_d) CUDA_SAFE_CALL(cudaFree(buff_list_.position_d));
        if (buff_list_.velocity) CUDA_SAFE_CALL(cudaFree(buff_list_.velocity));
        if (buff_list_.evaluated_velocity) CUDA_SAFE_CALL(cudaFree(buff_list_.evaluated_velocity));

        if (!base_buffer_)
        {
            if (buff_list_.acceleration) CUDA_SAFE_CALL(cudaFree(buff_list_.acceleration));
            if (buff_list_.final_position) CUDA_SAFE_CALL(cudaFree(buff_list_.final_position));
            if (buff_list_.color) CUDA_SAFE_CALL(cudaFree(buff_list_.color));
        }
    }
    if (kBuffTypeHostPageable == type_)
    {
        delete[] buff_list_.position_d;
        delete[] buff_list_.velocity;
        delete[] buff_list_.evaluated_velocity;

        if (!base_buffer_)
        {
            delete[] buff_list_.acceleration;
            delete[] buff_list_.final_position;
            delete[] buff_list_.color;
        }
    }
    if (kBuffTypeHostPinned == type_)
    {
        if (buff_list_.position_d) CUDA_SAFE_CALL(cudaFreeHost(buff_list_.position_d));
        if (buff_list_.velocity) CUDA_SAFE_CALL(cudaFreeHost(buff_list_.velocity));

        if (!base_buffer_)
        {
            if (buff_list_.final_position) CUDA_SAFE_CALL(cudaFreeHost(buff_list_.final_position));
            if (buff_list_.color) CUDA_SAFE_CALL(cudaFreeHost(buff_list_.color));
        }
    }

    buff_list_ = ParticleBufferList{};
    type_ = kBuffTypeNone;
    capacity_ = 0U;
    base_buffer_ = nullptr;
}

void ParticleBufferObject::transfer(ParticleBufferObject &dst_buff_obj, unsigned int offset, unsigned int nump, cudaMemcpyKind kind)
{
    if (nump == 0) return;
    CUDA_SAFE_CALL(cudaMemcpy(dst_buff_obj.buff_list_.position_d + offset, buff_list_.position_d + offset, nump * sizeof(float4), kind));
    CUDA_SAFE_CALL(cudaMemcpy(dst_buff_obj.buff_list_.velocity + offset, buff_list_.velocity + offset, nump * sizeof(float3), kind));
    if (buff_list_.final_position && dst_buff_obj.buff_list_.final_position)
    {
        CUDA_SAFE_CALL(cudaMemcpy(dst_buff_obj.buff_list_.final_position + offset, buff_list_.final_position + offset, nump * sizeof(float3), kind));
    }
    if (buff_list_.color && dst_buff_obj.buff_list_.color)
    {
        CUDA_SAFE_CALL(cudaMemcpy(dst_buff_obj.buff_list_.color + offset, buff_list_.color + offset, nump * sizeof(unsigned int), kind));
    }
}

void ParticleBufferObject::swapObj(ParticleBufferObject &obj)
{
    swap(this->buff_list_, obj.buff_list_);
    swap(this->type_, obj.type_);
    swap(this->capacity_, obj.capacity_);
}

}
