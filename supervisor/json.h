#ifndef DS4_SUPERVISOR_JSON_H
#define DS4_SUPERVISOR_JSON_H

#include <stdbool.h>
#include <stddef.h>

typedef enum { JV_NULL, JV_FALSE, JV_TRUE, JV_NUM, JV_STR, JV_ARR, JV_OBJ } jv_type;

typedef struct jv {
    jv_type t;
    double n;
    char *s;
    int len;
    struct jv *kids;
    char **keys;
} jv;

jv *jv_parse(const char *text);
void jv_free(jv *v);

const jv *jv_get(const jv *o, const char *key);
const jv *jv_path(const jv *v, const char *path);
const jv *jv_at(const jv *a, int i);
int jv_len(const jv *v);
bool jv_is_arr(const jv *v);
bool jv_is_obj(const jv *v);
bool jv_is_num(const jv *v);
bool jv_is_str(const jv *v);
bool jv_is_true(const jv *v);
bool jv_is_false(const jv *v);
bool jv_truthy(const jv *v);
double jv_num(const jv *v, double dflt);
const char *jv_str(const jv *v);
const char *jv_s(const jv *v);

typedef struct {
    char *p;
    size_t len, cap;
    bool failed;
} jb;

void jb_puts(jb *b, const char *s);
void jb_putc(jb *b, char c);
void jb_printf(jb *b, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
void jb_str(jb *b, const char *s);
void jb_num(jb *b, double v);
void jb_value(jb *b, const jv *v);
void jb_free(jb *b);

#endif
