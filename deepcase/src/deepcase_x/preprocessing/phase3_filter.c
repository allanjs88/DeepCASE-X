/* Stream the original file, retaining remote LogOns in requested time ranges.
 * No sampling or labeling happens here. Output preserves physical input IDs.
 * Compile: gcc -O3 -std=c11 phase3_filter.c -o runs/phase3_filter
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <limits.h>

/* Input: CSV file with 9 fields, first is timestamp, last is event type.
 * Output: TSV file with physical input ID, then the original CSV row.
 * The first line of output is a comment with counts of scanned, remote LogOns,
 * emitted rows, and malformed rows.
 */
int main(int argc, char **argv) {
    if (argc != 3) return 2;
    FILE *ranges = fopen(argv[2], "r"), *input = fopen(argv[1], "r");
    if (!ranges || !input) { perror("open"); return 2; }
    long left, right, previous = -1, timestamp;
    int have_range = fscanf(ranges, "%ld %ld", &left, &right) == 2;
    char *line = NULL; size_t capacity = 0; ssize_t length;
    unsigned long long physical = 0, remote = 0, emitted = 0, malformed = 0;
    setvbuf(input, NULL, _IOFBF, 4 * 1024 * 1024);
    setvbuf(stdout, NULL, _IOFBF, 1024 * 1024);
    while ((length = getline(&line, &capacity, input)) >= 0) {
        ++physical;
        char *end; errno = 0; timestamp = strtol(line, &end, 10);
        if (errno || end == line || *end != ',') { ++malformed; continue; }
        if (timestamp < previous) { fprintf(stderr, "Decreasing time at %llu\n", physical); return 3; }
        previous = timestamp;
        while (have_range && timestamp > right)
            have_range = fscanf(ranges, "%ld %ld", &left, &right) == 2;
        /* Split in place; restore delimiters before emitting the original row. */
        char *fields[9], *delimiters[8]; int n = 1; fields[0] = line;
        for (char *p = line; *p; ++p) if (*p == ',') {
            if (n >= 9) { n = 10; break; }
            delimiters[n-1] = p; fields[n++] = p + 1;
        }
        if (n != 9) { ++malformed; continue; }
        for (int j = 0; j < 8; ++j) *delimiters[j] = '\0';
        int eligible = !strcmp(fields[7], "LogOn") && strcmp(fields[3], fields[4])
            && *fields[3] && *fields[4] && strcmp(fields[3], "?") && strcmp(fields[4], "?");
        remote += eligible;
        if (eligible && have_range && timestamp >= left) {
            for (int j = 0; j < 8; ++j) *delimiters[j] = ',';
            printf("%llu\t", physical);
            fwrite(line, 1, length, stdout);
            if (length && line[length-1] != '\n') putchar('\n');
            ++emitted;
        }
        if (physical % 50000000ULL == 0)
            fprintf(stderr, "Scan: %llu rows, %llu remote LogOns, %llu emitted\n", physical, remote, emitted);
    }
    if (ferror(input)) { perror("read"); return 4; }
    printf("#stats\t%llu\t%llu\t%llu\t%llu\n", physical, remote, emitted, malformed);
    free(line); fclose(input); fclose(ranges);
    return fflush(stdout) == 0 ? 0 : 5;
}
