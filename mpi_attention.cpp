#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <random>
#include <iomanip>
#include <mpi.h>

using namespace std;

void attentionSingle(const float* Q, const float* K, const float* V,
                     float* O, int seq_len, int dim) {
    
    vector<float> QKt(seq_len * seq_len);
    
    // QK^T
    for (int i = 0; i < seq_len; i++) {
        for (int j = 0; j < seq_len; j++) {
            float dot = 0.0f;
            for (int k = 0; k < dim; k++) {
                dot += Q[i * dim + k] * K[j * dim + k];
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
                sum += QKt[i * seq_len + j] * V[j * dim + k];
            }
            O[i * dim + k] = sum;
        }
    }
}


// MPI Attention - distributes (batch, head) pairs across ranks
void mpiAttention(const vector<float>& Q,
                  const vector<float>& K,
                  const vector<float>& V,
                  vector<float>& O,
                  int batch_size, int num_heads, int seq_len, int dim,
                  int rank, int num_procs) {
    
    int total_tasks = batch_size * num_heads;
    int chunk_size = seq_len * dim;  // Size of one (batch, head) block
    
    // Each rank processes a subset of tasks
    for (int task = rank; task < total_tasks; task += num_procs) {
        int batch = task / num_heads;
        int head = task % num_heads;
        int offset = (batch * num_heads + head) * chunk_size;
        
        attentionSingle(&Q[offset], &K[offset], &V[offset], &O[offset], seq_len, dim);
    }
    
    // Gather results from all ranks to rank 0
    if (num_procs > 1) {

        vector<float> O_global(O.size(), 0.0f);
        MPI_Allreduce(O.data(), O_global.data(), O.size(), MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
        O = O_global;
    }
}


void naiveAttention(const vector<float>& Q,
                    const vector<float>& K,
                    const vector<float>& V,
                    vector<float>& O,
                    int batch_size, int num_heads, int seq_len, int dim) {
    
    for (int batch = 0; batch < batch_size; batch++) {
        for (int head = 0; head < num_heads; head++) {
            int offset = (batch * num_heads + head) * seq_len * dim;
            attentionSingle(&Q[offset], &K[offset], &V[offset], &O[offset], seq_len, dim);
        }
    }
}


int main(int argc, char* argv[]) {

    MPI_Init(&argc, &argv);
    
    int rank, num_procs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &num_procs);
    
    int seq_len = 256, dim = 64, batch_size = 2, num_heads = 8, num_runs = 3;
    
    if (argc > 1) seq_len = atoi(argv[1]);
    if (argc > 2) dim = atoi(argv[2]);
    if (argc > 3) batch_size = atoi(argv[3]);
    if (argc > 4) num_heads = atoi(argv[4]);
    if (argc > 5) num_runs = atoi(argv[5]);
    
    if (rank == 0) {
        cout << "=== MPI Attention Benchmark ===" << endl;
        cout << "Configuration:" << endl;
        cout << "  Sequence Length: " << seq_len << endl;
        cout << "  Dimension: " << dim << endl;
        cout << "  Batch Size: " << batch_size << endl;
        cout << "  Number of Heads: " << num_heads << endl;
        cout << "  Number of Runs: " << num_runs << endl;
        cout << "  MPI Processes: " << num_procs << endl;
        cout << endl;
    }

    size_t size = (size_t)batch_size * num_heads * seq_len * dim;
    vector<float> Q(size), K(size), V(size), O_naive(size), O_mpi(size, 0.0f);
    
    // Initialize random (same seed on all ranks)
    if (rank == 0) {
        cout << "Initializing input tensors with random data..." << endl;
    }
    mt19937 gen(42);
    uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < size; i++) {
        Q[i] = dist(gen);
        K[i] = dist(gen);
        V[i] = dist(gen);
    }
    if (rank == 0) {
        cout << "Initialization complete." << endl;
        cout << endl;
    }
    if (rank == 0) {
        cout << "Initialization complete." << endl;
        cout << endl;
    }
    
    double naive_ms = 0.0;
    if (rank == 0) {
        cout << "Starting CPU (Naive) Benchmark on Rank 0..." << endl;
        auto t1 = chrono::high_resolution_clock::now();
        for (int run = 0; run < num_runs; run++) {
            naiveAttention(Q, K, V, O_naive, batch_size, num_heads, seq_len, dim);
            cout << "  Run " << (run + 1) << "/" << num_runs << " completed" << endl;
        }
        auto t2 = chrono::high_resolution_clock::now();
        naive_ms = chrono::duration<double, milli>(t2 - t1).count() / num_runs;
        cout << "CPU benchmark complete." << endl;
        cout << endl;
    }


    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) {
        cout << "Starting MPI Distributed Benchmark..." << endl;
        cout << "All " << num_procs << " processes working in parallel..." << endl;
    }
    auto t3 = chrono::high_resolution_clock::now();
    for (int run = 0; run < num_runs; run++) {
        fill(O_mpi.begin(), O_mpi.end(), 0.0f);
        mpiAttention(Q, K, V, O_mpi, batch_size, num_heads, seq_len, dim, rank, num_procs);
        if (rank == 0) {
            cout << "  Run " << (run + 1) << "/" << num_runs << " completed" << endl;
        }
    }
    auto t4 = chrono::high_resolution_clock::now();
    double mpi_ms = chrono::duration<double, milli>(t4 - t3).count() / num_runs;
    
    if (rank == 0) {
        cout << "MPI benchmark complete." << endl;
        cout << endl;
    }

    if (rank == 0) {
        cout << "=== Results ===" << endl;
        cout << "Naive CPU: " << fixed << setprecision(2) << naive_ms << " ms" << endl;
        cout << "MPI (" << num_procs << " procs): " << fixed << setprecision(2) << mpi_ms << " ms" << endl;
        double speedup = naive_ms / mpi_ms;
        double efficiency = speedup / num_procs * 100.0;
        cout << "Speedup:   " << fixed << setprecision(2) << speedup << "x" << endl;
        cout << "Efficiency: " << fixed << setprecision(2) << efficiency << "%" << endl;
        cout << endl;
    }
    
    MPI_Finalize();
    return 0;
}

