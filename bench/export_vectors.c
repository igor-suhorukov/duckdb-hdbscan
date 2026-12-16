/*
 * export_vectors — dump a FLOAT[] embedding column to a flat float32 file.
 *
 * Phase 0 of vulkan_backend_plan.md wants the CPU fit timed "on real collection
 * vectors".  Reading them out of DuckDB once, into a file the benchmark can slurp
 * in a single fread, keeps the measurement about HDBSCAN rather than about the
 * scan.
 *
 * Rows come back ordered by hash(task_id) — a deterministic permutation — so that
 * the first m rows of the file are a uniform sample of the collection rather than
 * whatever the first m task ids happen to be.  That is what makes the m = 8k / 20k
 * / 38k points of the sweep comparable to each other.
 *
 * Output: magic "HDBV" | uint32 m | uint32 n | m*n float32, row-major.
 *
 * Build: see bench/build.sh
 */
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "duckdb.h"

static void die(const char *what, const char *detail) {
    fprintf(stderr, "export_vectors: %s%s%s\n", what, detail ? ": " : "", detail ? detail : "");
    exit(1);
}

int main(int argc, char **argv) {
    if (argc < 4 || argc > 5) {
        fprintf(stderr,
                "usage: export_vectors <db> <table> <out.f32> [limit]\n"
                "  e.g. export_vectors sample.db sample_embeddings sample.f32\n");
        return 2;
    }
    const char *db_path = argv[1];
    const char *table = argv[2];
    const char *out_path = argv[3];
    const char *limit = (argc == 5) ? argv[4] : NULL;

    /* The table name is interpolated, so refuse anything that is not a plain
     * identifier rather than hand a crafted string to the parser. */
    for (const char *p = table; *p; ++p) {
        int ok = (*p >= 'a' && *p <= 'z') || (*p >= 'A' && *p <= 'Z') ||
                 (*p >= '0' && *p <= '9') || *p == '_';
        if (!ok) die("table name must be [A-Za-z0-9_]+", table);
    }
    if (limit) {
        for (const char *p = limit; *p; ++p) {
            if (*p < '0' || *p > '9') die("limit must be a non-negative integer", limit);
        }
    }

    duckdb_config config;
    if (duckdb_create_config(&config) == DuckDBError) die("duckdb_create_config failed", NULL);
    duckdb_set_config(config, "access_mode", "READ_ONLY");
    duckdb_set_config(config, "threads", "8");

    duckdb_database db;
    char *err = NULL;
    if (duckdb_open_ext(db_path, &db, config, &err) == DuckDBError) {
        duckdb_destroy_config(&config);
        die("open", err ? err : "?");
    }
    duckdb_destroy_config(&config);

    duckdb_connection con;
    if (duckdb_connect(db, &con) == DuckDBError) die("connect failed", NULL);

    char sql[512];
    snprintf(sql, sizeof(sql),
             "SELECT embedding_vector FROM %s WHERE embedding_vector IS NOT NULL "
             "ORDER BY hash(task_id), task_id, embedding_index%s%s",
             table, limit ? " LIMIT " : "", limit ? limit : "");

    duckdb_result result;
    if (duckdb_query(con, sql, &result) == DuckDBError) die("query", duckdb_result_error(&result));

    FILE *out = fopen(out_path, "wb");
    if (!out) die("cannot open output", out_path);

    /* Placeholder header; rewritten once m and n are known. */
    uint32_t header[3] = {0, 0, 0};
    memcpy(header, "HDBV", 4);
    if (fwrite(header, sizeof(header), 1, out) != 1) die("write header", out_path);

    uint64_t rows = 0;
    uint32_t n = 0;
    for (;;) {
        duckdb_data_chunk chunk = duckdb_fetch_chunk(result);
        if (!chunk) break;
        idx_t size = duckdb_data_chunk_get_size(chunk);
        duckdb_vector vec = duckdb_data_chunk_get_vector(chunk, 0);
        duckdb_list_entry *entries = (duckdb_list_entry *)duckdb_vector_get_data(vec);
        uint64_t *validity = duckdb_vector_get_validity(vec);
        duckdb_vector child = duckdb_list_vector_get_child(vec);
        float *child_data = (float *)duckdb_vector_get_data(child);
        uint64_t *child_validity = duckdb_vector_get_validity(child);

        for (idx_t r = 0; r < size; ++r) {
            if (!duckdb_validity_row_is_valid(validity, r)) continue;
            uint64_t len = entries[r].length;
            if (n == 0) {
                if (len == 0) die("first row has an empty vector", table);
                n = (uint32_t)len;
            } else if (len != n) {
                fprintf(stderr, "export_vectors: ragged vector at row %" PRIu64
                                " (%" PRIu64 " != %u)\n", rows, len, n);
                exit(1);
            }
            for (uint64_t k = 0; k < len; ++k) {
                if (!duckdb_validity_row_is_valid(child_validity, entries[r].offset + k)) {
                    die("NULL element inside a vector", table);
                }
            }
            if (fwrite(child_data + entries[r].offset, sizeof(float), n, out) != n) {
                die("short write", out_path);
            }
            ++rows;
        }
        duckdb_destroy_data_chunk(&chunk);
    }
    duckdb_destroy_result(&result);
    duckdb_disconnect(&con);
    duckdb_close(&db);

    if (rows == 0) die("no rows exported", table);
    if (rows > 0xFFFFFFFFull) die("more rows than the header can hold", table);

    header[1] = (uint32_t)rows;
    header[2] = n;
    if (fseek(out, 0, SEEK_SET) != 0) die("seek", out_path);
    if (fwrite(header, sizeof(header), 1, out) != 1) die("rewrite header", out_path);
    if (fclose(out) != 0) die("close", out_path);

    printf("%s: %" PRIu64 " x %u -> %s (%.1f MB)\n", table, rows, n, out_path,
           (double)rows * n * sizeof(float) / 1e6);
    return 0;
}
