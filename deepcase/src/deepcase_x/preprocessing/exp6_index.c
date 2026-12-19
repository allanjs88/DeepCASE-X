/* Sparse seek index over sorted LANL auth. Preserve original physical row numbers. */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    FILE *tokens = fopen(argv[2], "w");
    if (!tokens) return 2;
    char *seen[4096] = {0};
    int distinct=0;
    FILE *in = fopen(argv[1], "rb");
    if (!in) { perror("auth"); return 2; }
    setvbuf(in,NULL,_IOFBF,4194304);
    char *row=NULL, *end;
    size_t cap=0;
    ssize_t n;
    int64_t offset=0, line=0, count=0;
    long previous=-1, bucket=-1;
    while ((n=getline(&row,&cap,in))>=0) {
        long t=strtol(row,&end,10);
        if (t<previous || t<0 || end==row || *end!=',') return 3;
        previous=t;
        if (t/60!=bucket) {
            bucket=t/60;
            printf("%ld %"PRId64" %"PRId64" %"PRId64"\n",t,offset,line,count);
        }
        if (strstr(end,",LogOn,")) {
            char *fields[8], *p=end+1;
            for(int j=0;j<7;j++) {
                fields[j]=p;
                p=strchr(p,',');
                if(!p) return 4;
                *p++=0;
            }
            p[strcspn(p,"\r\n")]=0;
            fields[7]=p;
            char *src=fields[2], *dst=fields[3];
            if (*src && *dst && strcmp(src,dst) && strcmp(src,"?") && strcmp(dst,"?")
                    && !strcmp(fields[6],"LogOn")) {
                count++;
                char name[1024];
                int len=snprintf(name,sizeof name,"%s|%s|LogOn|%s|%d",fields[4],
                        fields[5],fields[7],strcmp(fields[0],fields[1])!=0);
                if (len<0 || len>=(int)sizeof name) return 5;
                int j=0;
                while(j<distinct && strcmp(name,seen[j])) j++;
                if(j==distinct) {
                    if(distinct>=4096) return 6;
                    seen[distinct++]=strdup(name);
                    fprintf(tokens,"%ld %s\n",t,name);
                }
            }
        }
        offset+=n;
        if (++line%100000000==0) fprintf(stderr,"Indexed %"PRId64" rows through second %ld\n",line,t);
    }
    printf("%ld %"PRId64" %"PRId64" %"PRId64"\n",previous+1,offset,line,count);
    free(row);
    return fclose(tokens)!=0 || ferror(in) || fflush(stdout)!=0;
}
