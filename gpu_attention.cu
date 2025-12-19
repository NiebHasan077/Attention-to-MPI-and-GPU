#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <random>
#include <iomanip>
#include <cuda_runtime.h>

using namespace std;

// Kernel 1: Compute QK^T
// Each thread computes one element of the N×N matrix
__global__ void qkt_kernel(const float* Q, const float* K, float* QKt,
                           int seq_len, int dim, int batch_size, int num_heads) {
    int batch = blockIdx.z / num_heads;
    int head = blockIdx.z % num_heads;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < seq_len && col < seq_len) {
        int base = (batch * num_heads + head) * seq_len * dim;
        
        float dot = 0.0f;
        for (int k = 0; k < dim; k++) {
            dot += Q[base + row * dim + k] * K[base + col * dim + k];
        }
        
        int qkt_base = (batch * num_heads + head) * seq_len * seq_len;
        QKt[qkt_base + row * seq_len + col] = dot;
    }
}

// Kernel 2: Softmax (per row)
// Each thread handles one row
__global__ void softmax_kernel(float* QKt, int seq_len, int batch_size, int num_heads) {
    int batch = blockIdx.y / num_heads;
    int head = blockIdx.y % num_heads;
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < seq_len) {
        int base = (batch * num_heads + head) * seq_len * seq_len + row * seq_len;
        
        // Compute exp and sum
        float exp_sum = 0.0f;
        for (int col = 0; col < seq_len; col++) {
            QKt[base + col] = expf(QKt[base + col]);
            exp_sum += QKt[base + col];
        }
        
        // Normalize
        for (int col = 0; col < seq_len; col++) {
            QKt[base + col] /= exp_sum;
        }
    }
}

// Kernel 3: Compute P @ V
// Each thread computes one element of the output
__global__ void pv_kernel(const float* QKt, const float* V, float* O,
                          int seq_len, int dim, int batch_size, int num_heads) {
    int batch = blockIdx.z / num_heads;
    int head = blockIdx.z % num_heads;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < seq_len && col < dim) {
        int qkt_base = (batch * num_heads + head) * seq_len * seq_len;
        int v_base = (batch * num_heads + head) * seq_len * dim;
        
        float sum = 0.0f;
        for (int j = 0; j < seq_len; j++) {
            sum += QKt[qkt_base + row * seq_len + j] * V[v_base + j * dim + col];
        }
        
        int o_base = (batch * num_heads + head) * seq_len * dim;
        O[o_base + row * dim + col] = sum;
    }
}

void cudaAttention(const vector<float>& Q,
                   const vector<float>& K,
                   const vector<float>& V,
                   vector<float>& O,
                   int batch_size, int num_heads, int seq_len, int dim) {
    
    size_t tensor_size = batch_size * num_heads * seq_len * dim * sizeof(float);
    size_t qkt_size = batch_size * num_heads * seq_len * seq_len * sizeof(float);
    
    // Allocate device memory
    float *d_Q, *d_K, *d_V, *d_O, *d_QKt;
    cudaMalloc(&d_Q, tensor_size);
    cudaMalloc(&d_K, tensor_size);
    cudaMalloc(&d_V, tensor_size);
    cudaMalloc(&d_O, tensor_size);
    cudaMalloc(&d_QKt, qkt_size);
    
    // Copy input to device
    cudaMemcpy(d_Q, Q.data(), tensor_size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, K.data(), tensor_size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, V.data(), tensor_size, cudaMemcpyHostToDevice);
    
    // Kernel 1: QK^T
    dim3 block1(16, 16);
    dim3 grid1((seq_len + 15) / 16, (seq_len + 15) / 16, batch_size * num_heads);
    qkt_kernel<<<grid1, block1>>>(d_Q, d_K, d_QKt, seq_len, dim, batch_size, num_heads);
    
    // Kernel 2: Softmax
    dim3 block2(256);
    dim3 grid2((seq_len + 255) / 256, batch_size * num_heads);
    softmax_kernel<<<grid2, block2>>>(d_QKt, seq_len, batch_size, num_heads);
    
    // Kernel 3: P @ V
    dim3 block3(16, 16);
    dim3 grid3((dim + 15) / 16, (seq_len + 15) / 16, batch_size * num_heads);
    pv_kernel<<<grid3, block3>>>(d_QKt, d_V, d_O, seq_len, dim, batch_size, num_heads);
    
    // Copy output back to host
    cudaMemcpy(O.data(), d_O, tensor_size, cudaMemcpyDeviceToHost);
    
    // Free device memory
    cudaFree(d_Q);
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_O);
    cudaFree(d_QKt);
}

// Kernel-only execution for benchmarking (assumes data already on device)
void cudaAttentionKernelsOnly(float* d_Q, float* d_K, float* d_V, 
                               float* d_O, float* d_QKt,
                               int batch_size, int num_heads, int seq_len, int dim) {
    
    // Kernel 1: QK^T
    dim3 block1(16, 16);
    dim3 grid1((seq_len + 15) / 16, (seq_len + 15) / 16, batch_size * num_heads);
    qkt_kernel<<<grid1, block1>>>(d_Q, d_K, d_QKt, seq_len, dim, batch_size, num_heads);
    
    // Kernel 2: Softmax
    dim3 block2(256);
    dim3 grid2((seq_len + 255) / 256, batch_size * num_heads);
    softmax_kernel<<<grid2, block2>>>(d_QKt, seq_len, batch_size, num_heads);
    
    // Kernel 3: P @ V
    dim3 block3(16, 16);
    dim3 grid3((dim + 15) / 16, (seq_len + 15) / 16, batch_size * num_heads);
    pv_kernel<<<grid3, block3>>>(d_QKt, d_V, d_O, seq_len, dim, batch_size, num_heads);
}

void naiveAttention(const vector<float>& Q,
                    const vector<float>& K,
                    const vector<float>& V,
                    vector<float>& O,
                    int batch_size, int num_heads, int seq_len, int dim) {
    
    vector<float> QKt(seq_len * seq_len);
    
    for (int batch = 0; batch < batch_size; batch++) {
        for (int head = 0; head < num_heads; head++) {
            
            int base = (batch * num_heads + head) * seq_len * dim;
            
            // QK^T
            for (int i = 0; i < seq_len; i++) {
                for (int j = 0; j < seq_len; j++) {
                    float dot = 0.0f;
                    for (int k = 0; k < dim; k++) {
                        dot += Q[base + i * dim + k] * K[base + j * dim + k];
                    }
                    QKt[i * seq_len + j] = dot;
                }
            }
            
            // Softmax
            for (int i = 0; i < seq_len; i++) {
                float exp_sum = 0.0f;
                for (int j = 0; j < seq_len; j++) {
                    QKt[i * seq_len + j] = exp(QKt[i * seq_len + j]);
                    exp_sum += QKt[i * seq_len + j];
                }
                for (int j = 0; j < seq_len; j++) {
                    QKt[i * seq_len + j] /= exp_sum;
                }
            }
            
            // P @ V
            for (int i = 0; i < seq_len; i++) {
                for (int k = 0; k < dim; k++) {
                    float sum = 0.0f;
                    for (int j = 0; j < seq_len; j++) {
                        sum += QKt[i * seq_len + j] * V[base + j * dim + k];
                    }
                    O[base + i * dim + k] = sum;
                }
            }
        }
    }
}

int main(int argc, char* argv[]) {
    int seq_len = 256, dim = 64, batch_size = 2, num_heads = 8, num_runs = 3;
    
    if (argc > 1) seq_len = atoi(argv[1]);
    if (argc > 2) dim = atoi(argv[2]);
    if (argc > 3) batch_size = atoi(argv[3]);
    if (argc > 4) num_heads = atoi(argv[4]);
    if (argc > 5) num_runs = atoi(argv[5]);
    
    cout << "=== GPU Attention Benchmark ===" << endl;
    cout << "Configuration:" << endl;
    cout << "  Sequence Length: " << seq_len << endl;
    cout << "  Dimension: " << dim << endl;
    cout << "  Batch Size: " << batch_size << endl;
    cout << "  Number of Heads: " << num_heads << endl;
    cout << "  Number of Runs: " << num_runs << endl;
    cout << endl;
    
    // Allocate
    size_t size = (size_t)batch_size * num_heads * seq_len * dim;
    vector<float> Q(size), K(size), V(size), O_naive(size), O_cuda(size);
    
    // Initialize random
    cout << "Initializing input tensors with random data..." << endl;
    mt19937 gen(42);
    uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < size; i++) {
        Q[i] = dist(gen);
        K[i] = dist(gen);
        V[i] = dist(gen);
    }
    cout << "Initialization complete." << endl;
    cout << endl;
    
    // Benchmark naive CPU
    cout << "Starting CPU (Naive) Benchmark..." << endl;
    auto t1 = chrono::high_resolution_clock::now();
    for (int run = 0; run < num_runs; run++) {
        naiveAttention(Q, K, V, O_naive, batch_size, num_heads, seq_len, dim);
        cout << "  Run " << (run + 1) << "/" << num_runs << " completed" << endl;
    }
    auto t2 = chrono::high_resolution_clock::now();
    double naive_ms = chrono::duration<double, milli>(t2 - t1).count() / num_runs;
    cout << "CPU benchmark complete." << endl;
    cout << endl;
    
    // Benchmark CUDA
    cout << "Starting GPU (CUDA) Benchmark..." << endl;
    cout << "Allocating device memory and transferring data..." << endl;
    
    size_t tensor_size = batch_size * num_heads * seq_len * dim * sizeof(float);
    size_t qkt_size = batch_size * num_heads * seq_len * seq_len * sizeof(float);
    
    // Allocate device memory (done once)
    float *d_Q, *d_K, *d_V, *d_O, *d_QKt;
    cudaMalloc(&d_Q, tensor_size);
    cudaMalloc(&d_K, tensor_size);
    cudaMalloc(&d_V, tensor_size);
    cudaMalloc(&d_O, tensor_size);
    cudaMalloc(&d_QKt, qkt_size);
    
    // Copy input to device (done once)
    cudaMemcpy(d_Q, Q.data(), tensor_size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, K.data(), tensor_size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, V.data(), tensor_size, cudaMemcpyHostToDevice);
    
    cout << "Starting kernel execution benchmark..." << endl;
    auto t3 = chrono::high_resolution_clock::now();
    for (int run = 0; run < num_runs; run++) {
        cudaAttentionKernelsOnly(d_Q, d_K, d_V, d_O, d_QKt, batch_size, num_heads, seq_len, dim);
        cudaDeviceSynchronize();
        cout << "  Run " << (run + 1) << "/" << num_runs << " completed" << endl;
    }
    auto t4 = chrono::high_resolution_clock::now();
    double cuda_ms = chrono::duration<double, milli>(t4 - t3).count() / num_runs;
    
    // Copy output back to host (done once, after timing)
    cudaMemcpy(O_cuda.data(), d_O, tensor_size, cudaMemcpyDeviceToHost);
    
    // Free device memory
    cudaFree(d_Q);
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_O);
    cudaFree(d_QKt);
    
    cout << "GPU benchmark complete." << endl;
    cout << endl;
    
    cout << "=== Results ===" << endl;
    cout << "Naive CPU: " << fixed << setprecision(2) << naive_ms << " ms" << endl;
    cout << "CUDA GPU:  " << fixed << setprecision(2) << cuda_ms << " ms" << endl;
    cout << "Speedup:   " << fixed << setprecision(2) << (naive_ms / cuda_ms) << "x" << endl;
    cout << endl;
    
    return 0;
}
