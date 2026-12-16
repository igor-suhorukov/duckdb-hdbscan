/*
 * concurrent_check — §7.8 of vulkan_backend_plan.md: two connections in ONE
 * process running hdbscan() simultaneously, with the Vulkan path forced on.
 *
 * What it guards: the GPU backend keeps process-global state — the device
 * context (2.7), the pipeline cache, and each cached pipeline's descriptor
 * set, which is rebound per fit.  Submission is serialised inside the context
 * (2.6) and whole fits are serialised by vk_hdbscan's fit mutex; this test is
 * the executable claim that those two locks are enough: N threads fitting at
 * once must neither deadlock nor produce anything different from the same fit
 * run alone.
 *
 * The data is synthetic and deterministic (no random()), so the reference
 * checksum is stable across runs and processes.  Build: see bench/build.sh.
 */
#include <duckdb.h>

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define THREADS 4
#define FITS_PER_THREAD 3

static const char *kSetup =
    "CREATE TABLE points AS "
    "SELECT i AS key, "
    "       [CAST(sin(i * 0.7) + (i % 3) * 4 AS FLOAT), "
    "        CAST(cos(i * 1.3) + (i % 3) * 4 AS FLOAT), "
    "        CAST(sin(i * 2.1) AS FLOAT)] AS vec "
    "FROM range(3000) t(i)";

/* The partition, order- and numbering-independently: labels renamed to each
 * cluster's minimum key, rows checksummed in key order. */
static const char *kFit =
    "SELECT md5(string_agg(key || ':' || canon, ',' ORDER BY key)) FROM ("
    "  SELECT key, CASE WHEN label < 0 THEN '-1' "
    "              ELSE CAST(min(key) OVER (PARTITION BY label) AS VARCHAR) END AS canon "
    "  FROM (SELECT UNNEST(hdbscan(key, vec, min_cluster_size := 3, min_samples := 1), "
    "                      recursive := true) "
    "        FROM points))";

/* The medoids, as a second fit, so that K3 is inside the test too: it is a
 * second GPU entry point taking the same fit mutex, and concurrent fits now
 * interleave MST and medoid work on one device.  The synthetic data is three
 * clusters of ~1000, which clears K3's profitability gate without any override.
 *
 * Separate rather than one more column on kFit because DuckDB cannot plan
 * calculate_medoid := true together with a window function -- "INTERNAL Error:
 * Failed to cast expression to type" out of PhysicalPlanGenerator, reproducible
 * on the CPU backend with no Vulkan anywhere, so it is not this backend's.
 * Medoid rows need no canonicalisation anyway: they are keys, not cluster ids.
 *
 * min_cluster_size is 100 here rather than kFit's 3 so that the three blobs
 * come back as three clusters of 1000: at min_cluster_size 3 this data breaks
 * into 729 clusters averaging 3.9 members, which K3's profitability gate
 * refuses (§5.5) -- and a concurrency test that never reaches the kernel is
 * worse than no test, because it passes. */
static const char *kFitMedoids =
    "SELECT md5(string_agg(key || ':' || is_medoid::INT, ',' ORDER BY key)) FROM ("
    "  SELECT key, is_medoid "
    "  FROM (SELECT UNNEST(hdbscan(key, vec, min_cluster_size := 100, min_samples := 5, "
    "                              calculate_medoid := true), "
    "                      recursive := true) "
    "        FROM points))";

static duckdb_database g_db;
static pthread_barrier_t g_barrier;
#define DIGEST 80 /* two md5s and a separator */

static char g_result[THREADS][FITS_PER_THREAD][DIGEST];
static int g_failed = 0;

static int RunOne(duckdb_connection con, const char *sql, char *out, size_t cap) {
    duckdb_result res;
    if (duckdb_query(con, sql, &res) != DuckDBSuccess) {
        fprintf(stderr, "concurrent_check: query failed: %s\n", duckdb_result_error(&res));
        duckdb_destroy_result(&res);
        return 1;
    }
    char *v = duckdb_value_varchar(&res, 0, 0);
    snprintf(out, cap, "%s", v ? v : "(null)");
    duckdb_free(v);
    duckdb_destroy_result(&res);
    return 0;
}

/* One "fit" is both queries, so a thread's turn on the device covers the MST
 * kernels and the medoid kernel rather than only the first. */
static int RunFit(duckdb_connection con, char out[DIGEST]) {
    char partition[40], medoids[40];
    if (RunOne(con, kFit, partition, sizeof(partition))) return 1;
    if (RunOne(con, kFitMedoids, medoids, sizeof(medoids))) return 1;
    snprintf(out, DIGEST, "%s/%s", partition, medoids);
    return 0;
}

static void *Worker(void *arg) {
    const long id = (long)arg;
    duckdb_connection con;
    if (duckdb_connect(g_db, &con) != DuckDBSuccess) {
        fprintf(stderr, "concurrent_check: connect failed on thread %ld\n", id);
        __atomic_store_n(&g_failed, 1, __ATOMIC_SEQ_CST);
        return NULL;
    }
    /* Everyone reaches the line, then everyone fits at once. */
    pthread_barrier_wait(&g_barrier);
    for (int f = 0; f < FITS_PER_THREAD; ++f) {
        if (RunFit(con, g_result[id][f])) {
            __atomic_store_n(&g_failed, 1, __ATOMIC_SEQ_CST);
            break;
        }
    }
    duckdb_disconnect(&con);
    return NULL;
}

int main(void) {
    /* The point of the exercise: the GPU path, not the CPU one. */
    setenv("DUCKDB_HDBSCAN_VULKAN", "1", 1);

    if (duckdb_open(NULL, &g_db) != DuckDBSuccess) {
        fprintf(stderr, "concurrent_check: cannot open database\n");
        return 1;
    }

    duckdb_connection setup;
    if (duckdb_connect(g_db, &setup) != DuckDBSuccess) return 1;
    duckdb_result res;
    if (duckdb_query(setup, kSetup, &res) != DuckDBSuccess) {
        fprintf(stderr, "concurrent_check: setup failed: %s\n", duckdb_result_error(&res));
        return 1;
    }
    duckdb_destroy_result(&res);

    /* The sequential answer everything else must reproduce. */
    char reference[DIGEST];
    if (RunFit(setup, reference)) return 1;
    printf("reference  : %s\n", reference);

    pthread_barrier_init(&g_barrier, NULL, THREADS);
    pthread_t threads[THREADS];
    for (long t = 0; t < THREADS; ++t) pthread_create(&threads[t], NULL, Worker, (void *)t);
    for (long t = 0; t < THREADS; ++t) pthread_join(threads[t], NULL);
    pthread_barrier_destroy(&g_barrier);

    int mismatched = 0;
    for (int t = 0; t < THREADS; ++t) {
        for (int f = 0; f < FITS_PER_THREAD; ++f) {
            if (strcmp(g_result[t][f], reference) != 0) {
                fprintf(stderr, "thread %d fit %d: %s != reference\n", t, f, g_result[t][f]);
                mismatched = 1;
            }
        }
    }
    duckdb_disconnect(&setup);
    duckdb_close(&g_db);

    if (g_failed || mismatched) {
        printf("concurrent  : FAILED\n");
        return 1;
    }
    printf("concurrent : %d threads x %d fits, all identical to the reference\n", THREADS,
           FITS_PER_THREAD);
    return 0;
}
