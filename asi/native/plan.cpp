// Быстрое ядро плана: «пройдёт ли дверь, если прийти через d ходов, подождать w
// или толкнуть». Делает ровно то же, что Passability.predict и цикл ожидания в
// CausalAgent._timed_view (asi/agents/causal.py), но на C++: там уходило ~65% времени.
// Результат обязан совпадать с Python до бита (тест tests/test_native.py). Если значение
// не влезает в код, scan/predict возвращают None — этот случай считается на Python.
//
// Гипотеза компилируется в дерево узлов; её исход («условие») кодируется числом:
// атом — 15 бит (значение + смещение, «never» = 0), «И» — склейка кодов частей.
// В Python «условие» — ключ словаря опыта; True == 1 там тоже один ключ, так что
// кодирование bool как 0/1 сохраняет смысл. Всё, что не укладывается в эти рамки,
// возвращает None — и агент работает на Python, как раньше.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <array>
#include <deque>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

const long long NEVER = -1000000000LL;
const int BITS = 15;
// код сочетания значений частей: по BITS бит на часть. 128 бит — до 8 частей в «И»
// (правила из 5–7 частей на последних уровнях учебного плана тоже считаются на C++)
__extension__ typedef unsigned __int128 Code;
const int MAX_WIDTH = 128 / BITS;
const long long OFFSET = 1LL << 14;

enum Op { NONE, ITEM, PHASE, SINCE, TRY, ORDER, AFTER, COUNT, PROG_DT, PROG_N, PROG_LIN, PROG_NZ, AND, IN, ALL, ANY };
enum Test { T_OLD, T_VAL, T_GE, T_EQ };   // шаг 6.2: проверки выражений над счётом (T_OLD — in/mod)

struct Node {
    int op = NONE;
    PyObject *x = nullptr, *y = nullptr;   // типы клеток (ключи словарей), свои ссылки
    bool x_me = false, y_me = false;       // "me" — тип самой двери
    long long k = 0;                       // период, предел, модуль, окно; «да/нет»: от
    long long hi = 0;                      // «да/нет» (шаг 4.37): значение части в [k, hi]
    bool in_test = false, k_none = false;  // проверка («в окне» или «остаток»)
    int left = -1, right = -1, width = 1;  // для «И»
    std::vector<int> kids;                 // ритуал: части «да/нет» (узлы IN)
    long long xk = 0, yk = 0;              // x, y как числа (ключи last/counts — числа)
    int tk = T_OLD;                        // шаг 6.2: вид проверки выражения
    std::vector<std::pair<long long, long long>> terms;   // Σ c·n(x): (x, c); «сколько нажато»: (x, 0)
    bool xint = false, yint = false;       // нечисловой ключ в числовом словаре не найдётся
};

struct Hyp {
    int root;
    bool is_tuple;
    double loss;
    std::vector<std::pair<Code, std::pair<long long, long long>>> table;   // код -> (m, n)
};

struct Model {
    std::vector<Node> nodes;
    std::vector<Hyp> hyps;
    double no_data, plausible;
    // одинаковые части разных гипотез — один узел (шаг 4.58): ритуал, склейки «И» и
    // простые гипотезы делят «кнопка не дальше 12 шагов назад» и т. п., и значение узла
    // в ситуации считается один раз (Memo), а не для каждой гипотезы заново
    std::unordered_map<std::string, int> uniq;
    ~Model() {
        for (auto &n : nodes) {
            Py_XDECREF(n.x);
            Py_XDECREF(n.y);
        }
    }
};

bool atom_code(long long v, Code *out) {
    long long c = v + OFFSET + 1;
    if (c < 1 || c >= (1LL << BITS)) return false;
    *out = (Code)c;
    return true;
}

bool streq(PyObject *o, const char *s) {
    return PyUnicode_Check(o) && PyUnicode_CompareWithASCIIString(o, s) == 0;
}

bool get_ll(PyObject *o, long long *v) {
    if (!PyLong_Check(o)) return false;          // bool — подкласс int
    int overflow = 0;
    *v = PyLong_AsLongLongAndOverflow(o, &overflow);
    return !overflow && !(*v == -1 && PyErr_Occurred());
}

// разбор имени гипотезы в узлы; -1 — не умею (тогда вся модель — на Python)
// узел в модель; такой же уже есть — его номер, а ссылки нового отдаются
int intern_node(Model &m, Node &n) {
    bool same_ok = (!n.x || n.xint || n.x_me) && (!n.y || n.yint || n.y_me);
    std::string key;
    if (same_ok) {
        long long f[] = {n.op, n.k, n.hi, n.in_test, n.k_none, n.x_me, n.y_me, n.left, n.right, n.width,
                         n.x != nullptr, n.xint, n.xk, n.y != nullptr, n.yint, n.yk, (long long)n.kids.size(),
                         n.tk, (long long)n.terms.size()};
        key.append((const char *)f, sizeof f);
        key.append((const char *)n.terms.data(), n.terms.size() * sizeof(n.terms[0]));
        key.append((const char *)n.kids.data(), n.kids.size() * sizeof(int));
        auto it = m.uniq.find(key);
        if (it != m.uniq.end()) {
            Py_XDECREF(n.x);
            Py_XDECREF(n.y);
            n.x = n.y = nullptr;
            return it->second;
        }
    }
    m.nodes.push_back(n);
    int i = (int)m.nodes.size() - 1;
    if (same_ok) m.uniq.emplace(std::move(key), i);
    return i;
}

int build(Model &m, PyObject *h) {
    Node n;
    // не смогли разобрать — отдаём уже взятые ссылки (иначе утечка)
    auto bad = [&n]() { Py_XDECREF(n.x); Py_XDECREF(n.y); n.x = n.y = nullptr; return -1; };
    if (h == Py_None) {
        n.op = NONE;
    } else if (PyLong_Check(h)) {
        n.op = ITEM;
        Py_INCREF(h);
        n.x = h;
    } else if (PyTuple_Check(h) && PyTuple_GET_SIZE(h) >= 2) {
        PyObject *kind = PyTuple_GET_ITEM(h, 0);
        Py_ssize_t sz = PyTuple_GET_SIZE(h);
        auto ref = [](PyObject *o) { Py_INCREF(o); return o; };
        if (streq(kind, "t") && sz == 2) {
            n.op = PHASE;
            if (!get_ll(PyTuple_GET_ITEM(h, 1), &n.k) || n.k <= 0) return bad();
        } else if (streq(kind, "since") && sz == 3) {
            n.op = SINCE;
            n.x = ref(PyTuple_GET_ITEM(h, 1));
            if (!get_ll(PyTuple_GET_ITEM(h, 2), &n.k)) return bad();
        } else if (streq(kind, "try") && sz == 2) {
            n.op = TRY;
            if (!get_ll(PyTuple_GET_ITEM(h, 1), &n.k) || n.k <= 0) return bad();
        } else if (streq(kind, "order") && sz == 2) {
            n.op = ORDER;
            n.x = ref(PyTuple_GET_ITEM(h, 1));
        } else if (streq(kind, "after") && sz == 3) {
            n.op = AFTER;
            n.x = ref(PyTuple_GET_ITEM(h, 1));
            n.y = ref(PyTuple_GET_ITEM(h, 2));
        } else if (streq(kind, "count") && sz == 3) {
            n.op = COUNT;
            n.x = ref(PyTuple_GET_ITEM(h, 1));
            if (!get_ll(PyTuple_GET_ITEM(h, 2), &n.k)) return bad();
        } else if (streq(kind, "prog") && sz == 3) {
            PyObject *e = PyTuple_GET_ITEM(h, 1), *test = PyTuple_GET_ITEM(h, 2);
            if (!PyTuple_Check(e) || !PyTuple_Check(test) || PyTuple_GET_SIZE(test) < 1) return bad();
            PyObject *tk = PyTuple_GET_ITEM(test, 0);
            if (PyTuple_GET_SIZE(test) == 1) {
                if (!streq(tk, "val")) return bad();
                n.tk = T_VAL;                      // шаг 6.2: само значение
            } else if (PyTuple_GET_SIZE(test) != 2) {
                return bad();
            } else if (streq(tk, "ge") || streq(tk, "eq")) {
                n.tk = streq(tk, "ge") ? T_GE : T_EQ;
                if (!get_ll(PyTuple_GET_ITEM(test, 1), &n.k)) return bad();
            } else if (streq(tk, "in")) {
                PyObject *tv = PyTuple_GET_ITEM(test, 1);
                n.in_test = true;
                if (tv == Py_None) n.k_none = true;
                else if (!get_ll(tv, &n.k)) return bad();
            } else if (streq(tk, "mod")) {
                if (!get_ll(PyTuple_GET_ITEM(test, 1), &n.k) || n.k <= 0) return bad();
            } else {
                return bad();
            }
            if (PyTuple_GET_SIZE(e) == 2 && (streq(PyTuple_GET_ITEM(e, 0), "lin") || streq(PyTuple_GET_ITEM(e, 0), "nz"))) {
                // шаг 6.2: ("lin", ((x, c), ...)) — Σ c·n(x); ("nz", (x, ...)) — сколько из них нажаты
                bool lin = streq(PyTuple_GET_ITEM(e, 0), "lin");
                PyObject *ts = PyTuple_GET_ITEM(e, 1);
                if (!PyTuple_Check(ts)) return bad();
                n.op = lin ? PROG_LIN : PROG_NZ;
                for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(ts); ++i) {
                    PyObject *q = PyTuple_GET_ITEM(ts, i);
                    long long x, c = 0;
                    if (lin) {
                        if (!PyTuple_Check(q) || PyTuple_GET_SIZE(q) != 2 || !get_ll(PyTuple_GET_ITEM(q, 0), &x)
                            || !get_ll(PyTuple_GET_ITEM(q, 1), &c)) return bad();
                    } else if (!get_ll(q, &x)) {
                        return bad();
                    }
                    n.terms.push_back({x, c});
                }
            } else if (PyTuple_GET_SIZE(e) == 3 && streq(PyTuple_GET_ITEM(e, 0), "dt")) {
                n.op = PROG_DT;
                PyObject *a = PyTuple_GET_ITEM(e, 1), *b = PyTuple_GET_ITEM(e, 2);
                n.x_me = streq(a, "me");
                n.y_me = streq(b, "me");
                n.x = ref(a);
                n.y = ref(b);
            } else if (n.tk != T_OLD) {
                return bad();                      // новые проверки — только у выражений над счётом
            } else if (PyTuple_GET_SIZE(e) == 2 && streq(PyTuple_GET_ITEM(e, 0), "n")) {
                n.op = PROG_N;
                n.x = ref(PyTuple_GET_ITEM(e, 1));
            } else {
                return bad();
            }
        } else if (streq(kind, "all") && sz == 2 && PyTuple_Check(PyTuple_GET_ITEM(h, 1))) {
            // ритуал (шаг 4.38): («all», ((часть, lo, hi), ...)) — каждая часть в отрезке
            PyObject *ps = PyTuple_GET_ITEM(h, 1);
            std::vector<int> kids;
            for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(ps); ++i) {
                PyObject *q = PyTuple_GET_ITEM(ps, i);
                Node in;
                if (!PyTuple_Check(q) || PyTuple_GET_SIZE(q) != 3 || !get_ll(PyTuple_GET_ITEM(q, 1), &in.k)
                    || !get_ll(PyTuple_GET_ITEM(q, 2), &in.hi)) return bad();
                int l = build(m, PyTuple_GET_ITEM(q, 0));
                if (l < 0) return bad();
                in.op = IN;
                in.left = l;
                kids.push_back(intern_node(m, in));
            }
            n.op = ALL;
            n.kids = kids;
        } else if (streq(kind, "any") && sz == 2 && PyTuple_Check(PyTuple_GET_ITEM(h, 1))) {
            // пути «ИЛИ» (шаг 4.67): («any», (ритуал, ...)) — верен хоть один ритуал
            PyObject *rs = PyTuple_GET_ITEM(h, 1);
            std::vector<int> kids;
            for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(rs); ++i) {
                int l = build(m, PyTuple_GET_ITEM(rs, i));
                if (l < 0 || m.nodes[l].op != ALL) return bad();
                kids.push_back(l);
            }
            n.op = ANY;
            n.kids = kids;
        } else if (streq(kind, "in") && sz == 4) {
            // часть «да/нет»: («in», часть, lo, hi) — значение части в [lo, hi]
            if (!get_ll(PyTuple_GET_ITEM(h, 2), &n.k) || !get_ll(PyTuple_GET_ITEM(h, 3), &n.hi)) return bad();
            int l = build(m, PyTuple_GET_ITEM(h, 1));
            if (l < 0) return bad();
            n.op = IN;
            n.left = l;
        } else if (streq(kind, "and") && sz == 3) {
            int l = build(m, PyTuple_GET_ITEM(h, 1));
            if (l < 0) return bad();
            int r = build(m, PyTuple_GET_ITEM(h, 2));
            if (r < 0) return bad();
            n.op = AND;
            n.left = l;
            n.right = r;
            n.width = m.nodes[l].width + m.nodes[r].width;
            if (n.width > MAX_WIDTH) return bad();
        } else {
            return bad();
        }
    } else {
        return bad();
    }
    n.xint = n.x && PyLong_Check(n.x) && get_ll(n.x, &n.xk);
    n.yint = n.y && PyLong_Check(n.y) && get_ll(n.y, &n.yk);
    return intern_node(m, n);
}

// ключ словаря опыта -> код (по форме гипотезы)
bool key_code(const Model &m, int ni, PyObject *key, Code *out) {
    const Node &n = m.nodes[ni];
    if (n.op == AND) {
        if (!PyTuple_Check(key) || PyTuple_GET_SIZE(key) != 2) return false;
        Code a, b;
        if (!key_code(m, n.left, PyTuple_GET_ITEM(key, 0), &a)) return false;
        if (!key_code(m, n.right, PyTuple_GET_ITEM(key, 1), &b)) return false;
        *out = (a << (BITS * m.nodes[n.right].width)) | b;
        return true;
    }
    if (streq(key, "never")) {
        *out = 0;
        return true;
    }
    long long v;
    if (!get_ll(key, &v)) return false;
    return atom_code(v, out);
}

// словарь {тип: число} как короткий список: один раз на вызов, а не поиск в словаре
// Python для каждой гипотезы на каждом шаге ожидания (так уходило ~15% времени)
typedef std::vector<std::pair<long long, long long>> KV;

struct Ctx {
    long long t, tries, me;
    PyObject *inv;
    const KV *last, *counts;               // counts == nullptr — счёта нет (None)
};

// d.get(x, dflt); has — ключ x числовой (иначе его в словаре нет)
inline long long lookup(const KV *d, bool has, long long x, long long dflt) {
    if (d && has)
        for (auto &kv : *d)
            if (kv.first == x) return kv.second;
    return dflt;
}

long long pymod(long long a, long long b) {
    long long r = a % b;
    return (r != 0 && ((r < 0) != (b < 0))) ? r + b : r;
}

// значения узлов в одной ситуации: memo_begin перед каждой новой ситуацией (predict,
// gain_of), дальше eval узла берёт готовое. Вычисление части чистое — тот же результат
std::vector<uint32_t> memo_stamp;
std::vector<Code> memo_val;
uint32_t memo_gen = 0;

void memo_begin(const Model &m) {
    if (memo_stamp.size() < m.nodes.size()) {
        memo_stamp.resize(m.nodes.size(), 0);
        memo_val.resize(m.nodes.size());
    }
    if (++memo_gen == 0) {                         // счётчик обошёл круг: всё забыть
        std::fill(memo_stamp.begin(), memo_stamp.end(), 0);
        memo_gen = 1;
    }
}

bool eval_node(const Model &m, int ni, const Ctx &c, Code *out);

// условие гипотезы в ситуации c -> код; false — не смог (ошибка/вне рамок)
bool eval(const Model &m, int ni, const Ctx &c, Code *out) {
    if (memo_stamp[(size_t)ni] == memo_gen) {
        *out = memo_val[(size_t)ni];
        return true;
    }
    if (!eval_node(m, ni, c, out)) return false;
    memo_stamp[(size_t)ni] = memo_gen;
    memo_val[(size_t)ni] = *out;
    return true;
}

bool eval_node(const Model &m, int ni, const Ctx &c, Code *out) {
    const Node &n = m.nodes[ni];
    long long v, a, b;
    switch (n.op) {
    case NONE:
        return atom_code(0, out);
    case ITEM: {
        int r = PySet_Contains(c.inv, n.x);
        if (r < 0) return false;
        return atom_code(r, out);
    }
    case PHASE:
        return atom_code(pymod(c.t, n.k), out);
    case SINCE:
        a = lookup(c.last, n.xint, n.xk, NEVER);
        return atom_code(std::min(c.t - a, n.k), out);
    case TRY:
        return atom_code(pymod(c.tries, n.k), out);
    case ORDER:
        a = lookup(c.last, n.xint, n.xk, NEVER);
        b = lookup(c.last, true, c.me, NEVER);
        return atom_code(a > b, out);
    case AFTER:
        a = lookup(c.last, n.xint, n.xk, NEVER);
        b = lookup(c.last, n.yint, n.yk, NEVER);
        return atom_code(a > b, out);
    case COUNT:
        a = lookup(c.counts, n.xint, n.xk, 0);
        return atom_code(std::min(a, n.k), out);
    case PROG_DT:
        a = n.x_me ? lookup(c.last, true, c.me, NEVER) : lookup(c.last, n.xint, n.xk, NEVER);
        b = n.y_me ? lookup(c.last, true, c.me, NEVER) : lookup(c.last, n.yint, n.yk, NEVER);
        if (a == NEVER || b == NEVER) {
            *out = 0;                              // "never"
            return true;
        }
        v = a - b;
        if (n.in_test) return atom_code(0 < v && (n.k_none || v <= n.k), out);
        return atom_code(pymod(v, n.k), out);
    case PROG_N:
        v = lookup(c.counts, n.xint, n.xk, 0);
        if (n.in_test) return atom_code(0 < v && (n.k_none || v <= n.k), out);
        return atom_code(pymod(v, n.k), out);
    case PROG_LIN:
    case PROG_NZ:                                // шаг 6.2
        v = 0;
        for (auto &tc : n.terms) {
            a = lookup(c.counts, true, tc.first, 0);
            v += n.op == PROG_LIN ? tc.second * a : (a > 0);
        }
        if (n.tk == T_VAL) return atom_code(v, out);
        if (n.tk == T_GE) return atom_code(v >= n.k, out);
        if (n.tk == T_EQ) return atom_code(v == n.k, out);
        if (n.in_test) return atom_code(0 < v && (n.k_none || v <= n.k), out);
        return atom_code(pymod(v, n.k), out);
    case ALL: {
        bool ok = true;                          // все части (без короткого замыкания:
        for (int ki : n.kids) {                  // «вне рамок» любой — считает Python)
            Code l;
            if (!eval(m, ki, c, &l)) return false;
            ok = ok && l == (Code)(OFFSET + 2);  // код «да» = atom_code(1)
        }
        return atom_code(ok, out);
    }
    case ANY: {
        bool ok = false;                         // все пути (без короткого замыкания, как ALL)
        for (int ki : n.kids) {
            Code l;
            if (!eval(m, ki, c, &l)) return false;
            ok = ok || l == (Code)(OFFSET + 2);
        }
        return atom_code(ok, out);
    }
    case IN: {
        Code l;
        if (!eval(m, n.left, c, &l)) return false;
        if (l == 0) return atom_code(0, out);   // «never» — не число: не в отрезке
        v = (long long)l - OFFSET - 1;
        return atom_code(n.k <= v && v <= n.hi, out);
    }
    case AND: {
        Code l, r;
        if (!eval(m, n.left, c, &l) || !eval(m, n.right, c, &r)) return false;
        *out = (l << (BITS * m.nodes[n.right].width)) | r;
        return true;
    }
    }
    return false;
}

// Passability.predict(inv, ctx=c) по короткому списку: (p, unsure); false — ошибка
bool predict(const Model &m, const Ctx &c, bool skip_tuples, double *p, bool *unsure) {
    size_t H = m.hyps.size();
    if (H == 0) return false;
    memo_begin(m);
    std::vector<double> score(H);
    std::vector<long long> mm(H), nn(H);
    double best = 0;
    size_t bi = 0;
    for (size_t i = 0; i < H; ++i) {
        const Hyp &h = m.hyps[i];
        Code code;
        if (!eval(m, h.root, c, &code)) return false;
        auto it = std::lower_bound(h.table.begin(), h.table.end(),
                                   std::make_pair(code, std::make_pair(LLONG_MIN, LLONG_MIN)));
        long long mv = 0, nv = 0;
        if (it != h.table.end() && it->first == code) {
            mv = it->second.first;
            nv = it->second.second;
        }
        mm[i] = mv;
        nn[i] = nv;
        score[i] = h.loss + (nv == 0 ? m.no_data : 0.0);
        if (i == 0 || score[i] < best) {           // min: первый из равных
            best = score[i];
            bi = i;
        }
    }
    bool u = false;
    for (size_t i = 0; i < H && !u; ++i) {
        if (skip_tuples && m.hyps[i].is_tuple) continue;
        if (nn[i] < 2 && score[i] - best < m.plausible) u = true;
    }
    *p = ((double)mm[bi] + 0.5) / (double)(nn[bi] + 1);
    *unsure = u;
    return true;
}

void free_model(PyObject *cap) {
    delete (Model *)PyCapsule_GetPointer(cap, "asi.plan");
}

// compile([(имя, потери, словарь опыта), ...], no_data, plausible) -> модель или None
PyObject *py_compile(PyObject *, PyObject *args) {
    PyObject *lst;
    double no_data, plausible;
    if (!PyArg_ParseTuple(args, "Odd", &lst, &no_data, &plausible)) return nullptr;
    PyObject *seq = PySequence_Fast(lst, "нужен список");
    if (!seq) return nullptr;
    Model *m = new Model();
    m->no_data = no_data;
    m->plausible = plausible;
    bool ok = true;
    Py_ssize_t N = PySequence_Fast_GET_SIZE(seq);
    for (Py_ssize_t i = 0; i < N && ok; ++i) {
        PyObject *it = PySequence_Fast_GET_ITEM(seq, i);
        if (!PyTuple_Check(it) || PyTuple_GET_SIZE(it) != 3) { ok = false; break; }
        PyObject *name = PyTuple_GET_ITEM(it, 0), *counts = PyTuple_GET_ITEM(it, 2);
        Hyp h;
        h.root = build(*m, name);
        h.is_tuple = PyTuple_Check(name);
        h.loss = PyFloat_AsDouble(PyTuple_GET_ITEM(it, 1));
        if (h.root < 0 || PyErr_Occurred() || !PyDict_Check(counts)) { ok = false; break; }
        PyObject *key, *val;
        Py_ssize_t pos = 0;
        while (PyDict_Next(counts, &pos, &key, &val)) {
            Code code;
            long long mv, nv;
            if (!key_code(*m, h.root, key, &code) || !PyList_Check(val) || PyList_GET_SIZE(val) < 2
                || !get_ll(PyList_GET_ITEM(val, 0), &mv) || !get_ll(PyList_GET_ITEM(val, 1), &nv)) {
                ok = false;
                break;
            }
            h.table.push_back({code, {mv, nv}});
        }
        std::sort(h.table.begin(), h.table.end());
        for (size_t j = 1; j < h.table.size() && ok; ++j)
            if (h.table[j].first == h.table[j - 1].first) ok = false;   // два ключа — один код
        m->hyps.push_back(std::move(h));
    }
    Py_DECREF(seq);
    PyErr_Clear();
    if (!ok || m->hyps.empty()) {
        delete m;
        Py_RETURN_NONE;
    }
    return PyCapsule_New(m, "asi.plan", free_model);
}

// словарь Python {int: int} -> KV; false — не числа (тогда вызов считается на Python)
bool to_kv(PyObject *d, KV *out) {
    PyObject *k, *v;
    Py_ssize_t pos = 0;
    out->clear();
    out->reserve((size_t)PyDict_GET_SIZE(d));
    while (PyDict_Next(d, &pos, &k, &v)) {
        long long a, b;
        if (!get_ll(k, &a) || !get_ll(v, &b)) return false;
        out->push_back({a, b});
    }
    return true;
}

// 1 — готово; 0 — ошибка Python (исключение); -1 — значения не числа (None, считать на Python)
int parse_ctx(PyObject *args, Model **m, Ctx *c, KV *last, KV *counts, long long *extra, int *skip) {
    PyObject *cap, *plast, *pcounts, *pme;
    if (!PyArg_ParseTuple(args, "OOLLOOOLp", &cap, &c->inv, &c->t, &c->tries, &plast, &pcounts,
                          &pme, extra, skip))
        return 0;
    *m = (Model *)PyCapsule_GetPointer(cap, "asi.plan");
    if (!*m) return 0;
    if (!PyAnySet_Check(c->inv) || !PyDict_Check(plast)
        || !(pcounts == Py_None || PyDict_Check(pcounts))) {
        PyErr_SetString(PyExc_TypeError, "inv — множество, last/counts — словари");
        return 0;
    }
    if (!get_ll(pme, &c->me) || !to_kv(plast, last)) return -1;
    if (pcounts == Py_None) {
        c->counts = nullptr;
    } else {
        if (!to_kv(pcounts, counts)) return -1;
        c->counts = counts;
    }
    c->last = last;
    return 1;
}

// ошибка Python — исключение; просто «вне рамок» (значение не влезло в код) — None,
// и вызывающий считает этот случай на Python
PyObject *fail() {
    if (PyErr_Occurred()) return nullptr;
    Py_RETURN_NONE;
}

// predict(модель, inv, t, tries, last, counts, me, 0, skip) -> (p, unsure)
PyObject *py_predict(PyObject *, PyObject *args) {
    Model *m;
    Ctx c;
    long long extra;
    int skip;
    KV last, counts;
    int ok = parse_ctx(args, &m, &c, &last, &counts, &extra, &skip);
    if (ok <= 0) return ok ? fail() : nullptr;
    double p;
    bool u;
    if (!predict(*m, c, skip, &p, &u)) return fail();
    return Py_BuildValue("(dO)", p, u ? Py_True : Py_False);
}

// двоичная энтропия, как _h2 в hypotheses.py (тот же libm log2, тот же порядок)
inline double h2(double p) {
    p = std::min(std::max(p, 1e-9), 1 - 1e-9);
    return -(p * std::log2(p) + (1 - p) * std::log2(1 - p));
}

// d[x] = v (как присваивание в словаре Python: есть ключ — заменить, нет — добавить)
inline void put(KV *d, long long x, long long v) {
    for (auto &kv : *d)
        if (kv.first == x) { kv.second = v; return; }
    d->push_back({x, v});
}

// взаимная информация исхода и гипотезы (как Passability.info_gain); false — вне рамок
bool gain_of(const Model &m, const double *w, const Ctx &c, double *out) {
    double mix = 0.0, ent = 0.0;
    memo_begin(m);
    for (size_t i = 0; i < m.hyps.size(); ++i) {
        const Hyp &h = m.hyps[i];
        Code code;
        if (!eval(m, h.root, c, &code)) return false;
        auto it = std::lower_bound(h.table.begin(), h.table.end(),
                                   std::make_pair(code, std::make_pair(LLONG_MIN, LLONG_MIN)));
        long long mv = 0, nv = 0;
        if (it != h.table.end() && it->first == code) {
            mv = it->second.first;
            nv = it->second.second;
        }
        double p = ((double)mv + 0.5) / (double)(nv + 1);
        mix += w[i] * p;
        ent += w[i] * h2(p);
    }
    double g = h2(mix) - ent;
    *out = g > 0.0 ? g : 0.0;
    return true;
}

// gain(модель, веса, inv, t, tries, last, counts, me, 0, 0) -> биты: взаимная информация
// исхода попытки и гипотезы, H(смесь) − Σ w·H(p) (как Passability.info_gain), или None.
// веса — байты float64 по гипотезе, в том же порядке, что и в compile
PyObject *py_gain(PyObject *, PyObject *args) {
    Py_ssize_t n = PyTuple_GET_SIZE(args);
    if (n != 10) {
        PyErr_SetString(PyExc_TypeError, "gain: 10 аргументов");
        return nullptr;
    }
    PyObject *wb = PyTuple_GET_ITEM(args, 1);
    if (!PyBytes_Check(wb)) {
        PyErr_SetString(PyExc_TypeError, "gain: веса — bytes");
        return nullptr;
    }
    PyObject *rest = PyTuple_New(9);
    if (!rest) return nullptr;
    for (Py_ssize_t i = 0, j = 0; i < 10; ++i) {
        if (i == 1) continue;
        PyObject *a = PyTuple_GET_ITEM(args, i);
        Py_INCREF(a);
        PyTuple_SET_ITEM(rest, j++, a);
    }
    Model *m;
    Ctx c;
    long long extra;
    int skip;
    KV last, counts;
    int ok = parse_ctx(rest, &m, &c, &last, &counts, &extra, &skip);
    Py_DECREF(rest);           // inv живёт в args: c.inv остаётся годным
    if (ok <= 0) return ok ? fail() : nullptr;
    size_t k = m->hyps.size();
    if ((size_t)PyBytes_GET_SIZE(wb) != k * sizeof(double)) {
        PyErr_SetString(PyExc_ValueError, "gain: весов не столько, сколько гипотез");
        return nullptr;
    }
    double g;
    if (!gain_of(*m, (const double *)PyBytes_AS_STRING(wb), c, &g)) return fail();
    return PyFloat_FromDouble(g);
}

// scan(модель, inv, t0, n_t, last, counts, me, max_wait, skip) -> (режим, w, p, unsure)
// режим: 0 — сразу, 1 — подождать w, 2 — толкнуть w раз (как в _timed_view)
PyObject *py_scan(PyObject *, PyObject *args) {
    Model *m;
    Ctx base;
    long long max_wait;
    int skip;
    KV last, counts;
    int ok = parse_ctx(args, &m, &base, &last, &counts, &max_wait, &skip);
    if (ok <= 0) return ok ? fail() : nullptr;
    long long n_t = base.tries;
    int mode = 0;
    long long cost = 0;
    double p;
    bool u;
    for (long long w = 0; w <= max_wait; ++w) {
        Ctx c = base;
        c.t = base.t + w;
        c.tries = n_t;
        if (!predict(*m, c, skip, &p, &u)) return fail();
        if (p > 0.5) { mode = 1; cost = w; break; }
        if (1 <= w && w <= 3 && n_t) {
            c.tries = n_t + w;
            if (!predict(*m, c, skip, &p, &u)) return fail();
            if (p > 0.5) { mode = 2; cost = w; break; }
        }
    }
    Ctx c = base;
    c.t = base.t + cost;
    c.tries = n_t + (mode == 2 ? cost : 0);
    if (!predict(*m, c, skip, &p, &u)) return fail();
    return Py_BuildValue("(iLdO)", mode, cost, p, u ? Py_True : Py_False);
}


struct Ev { long long x, age, k; };

// события плана: их не больше slots (≤ 3) и ещё одно на время вставки — без кучи
struct EvList {
    static const int CAP = 4;
    Ev e[CAP];
    int n = 0;
    size_t size() const { return (size_t)n; }
    bool empty() const { return n == 0; }
    const Ev *begin() const { return e; }
    const Ev *end() const { return e + n; }
    const Ev &operator[](size_t i) const { return e[i]; }
    bool push_back(const Ev &v) { if (n >= CAP) return false; e[n++] = v; return true; }
    bool push_front(const Ev &v) {
        if (n >= CAP) return false;
        for (int i = n; i > 0; --i) e[i] = e[i - 1];
        e[0] = v;
        ++n;
        return true;
    }
    void truncate(long long k) { if (n > k) n = (int)k; }
    bool operator==(const EvList &o) const {
        if (n != o.n) return false;
        for (int i = 0; i < n; ++i)
            if (e[i].x != o.e[i].x || e[i].age != o.e[i].age || e[i].k != o.e[i].k) return false;
        return true;
    }
};

inline uint64_t mix64(uint64_t h, uint64_t v) {      // splitmix64 поверх накопленного
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27; h *= 0x94d049bb133111ebULL;
    return h ^ (h >> 31);
}

// Вид двери во времени (ядро tview): last — копия «когда что было» (её дополняют план
// и след), counts — копия счёта или nullptr. 1 — готово, 0 — вне рамок (считает Python)
int tview_core(const Model &fm, const Model &am, const double *w, PyObject *inv, long long now,
               long long d, long long dist_s, long long n_t, KV &last, bool has_came, long long came,
               KV *counts, const EvList &ev, bool grammar, long long me, long long max_wait,
               bool skip, int *mode, long long *cost, double *p, bool *u, double *raw) {
    if (has_came) put(&last, came, now + dist_s - 1);   // на эту клетку план вступил шаг назад
    if (!ev.empty() && grammar) {                 // несколько событий, новые первыми
        if (!counts) return 0;
        bool has_prev = false;
        long long prev = 0;
        for (auto &e : ev) {
            long long v = now + dist_s - e.age - 1;
            if (has_prev && v >= prev) v = prev - 1;
            put(&last, e.x, v);
            prev = v;
            has_prev = true;
            put(counts, e.x, lookup(counts, true, e.x, 0) + e.k);
        }
    } else if (!ev.empty()) {
        put(&last, ev[0].x, now + dist_s - ev[0].age - 1);
    }
    Ctx base;
    base.t = now + d - 1;
    base.tries = n_t;
    base.me = me;
    base.inv = inv;
    base.last = &last;
    base.counts = counts;
    *mode = 0;
    *cost = 0;
    for (long long wt = 0; wt <= max_wait; ++wt) {
        Ctx c = base;
        c.t = base.t + wt;
        if (!predict(fm, c, skip, p, u)) return 0;
        if (*p > 0.5) { *mode = 1; *cost = wt; break; }
        if (1 <= wt && wt <= 3 && n_t) {
            c.tries = n_t + wt;
            if (!predict(fm, c, skip, p, u)) return 0;
            if (*p > 0.5) { *mode = 2; *cost = wt; break; }
        }
    }
    Ctx c = base;
    c.t = base.t + *cost;
    c.tries = n_t + (*mode == 2 ? *cost : 0);
    if (!predict(fm, c, skip, p, u) || !gain_of(am, w, c, raw)) return 0;
    return 1;
}

// tview(fast, all, веса, inv, now, d, dist_s, n_t, last_on, came, counts, ev, grammar, me,
//       max_wait, skip) -> (режим, цена, p, unsure, raw) или None (тогда считает Python).
// Всё, что делает CausalAgent._timed_view до «честности опытов», одним вызовом: контекст
// попытки (последние события + те, что в плане), ждать/толкать (как scan) и биты (как gain)
PyObject *py_tview(PyObject *, PyObject *args) {
    PyObject *fcap, *acap, *wb, *inv, *plast, *pcame, *pcounts, *pev;
    long long now, d, dist_s, n_t, me, max_wait;
    int grammar, skip;
    if (!PyArg_ParseTuple(args, "OOOOLLLLOOOOpLLp", &fcap, &acap, &wb, &inv, &now, &d, &dist_s, &n_t,
                          &plast, &pcame, &pcounts, &pev, &grammar, &me, &max_wait, &skip))
        return nullptr;
    Model *fm = (Model *)PyCapsule_GetPointer(fcap, "asi.plan");
    if (!fm) return nullptr;
    Model *am = (Model *)PyCapsule_GetPointer(acap, "asi.plan");
    if (!am) return nullptr;
    if (!PyBytes_Check(wb) || (size_t)PyBytes_GET_SIZE(wb) != am->hyps.size() * sizeof(double)
        || !PyAnySet_Check(inv) || !PyDict_Check(plast) || !(pcounts == Py_None || PyDict_Check(pcounts))
        || !(pev == Py_None || PyTuple_Check(pev))) {
        PyErr_SetString(PyExc_TypeError, "tview: неверные типы");
        return nullptr;
    }
    KV last, counts;
    if (!to_kv(plast, &last)) return fail();
    if (pcounts != Py_None && !to_kv(pcounts, &counts)) return fail();
    long long cm = 0;
    if (pcame != Py_None && !get_ll(pcame, &cm)) return fail();
    EvList ev;
    if (pev != Py_None && grammar) {
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(pev); ++i) {
            PyObject *e = PyTuple_GET_ITEM(pev, i);
            Ev v;
            if (!PyTuple_Check(e) || PyTuple_GET_SIZE(e) != 3 || !get_ll(PyTuple_GET_ITEM(e, 0), &v.x)
                || !get_ll(PyTuple_GET_ITEM(e, 1), &v.age) || !get_ll(PyTuple_GET_ITEM(e, 2), &v.k)
                || !ev.push_back(v))
                return fail();
        }
    } else if (pev != Py_None) {
        Ev v{0, 0, 0};
        if (PyTuple_GET_SIZE(pev) != 2 || !get_ll(PyTuple_GET_ITEM(pev, 0), &v.x)
            || !get_ll(PyTuple_GET_ITEM(pev, 1), &v.age))
            return fail();
        ev.push_back(v);
    }
    int mode;
    long long cost;
    double p, raw;
    bool u;
    if (!tview_core(*fm, *am, (const double *)PyBytes_AS_STRING(wb), inv, now, d, dist_s, n_t, last,
                    pcame != Py_None, cm, pcounts == Py_None ? nullptr : &counts, ev, grammar, me,
                    max_wait, skip, &mode, &cost, &p, &u, &raw))
        return fail();
    return Py_BuildValue("(iLdOd)", mode, cost, p, u ? Py_True : Py_False, raw);
}


// ---------------------------------------------------------------------------
// Поиск плана (цикл в ширину из CausalAgent.act): то же самое на C++. Состояние —
// (клетка, что в руках, что изменено в клетках по пути, события в плане). Ответы,
// которые внутри шага не меняются (можно ли сюда, вид двери во времени, предсказание
// простой клетки, что будет в руках), спрашиваются у Python один раз и запоминаются —
// в том же порядке, что и в Python-версии (это важно: так же создаются модели клеток).

struct State {
    long long x, y;
    int inv;
    std::vector<std::pair<long long, long long>> taken;   // клетка -> что в ней теперь
    EvList ev;
    bool broke = false;                                   // по пути закрыл открытую дверь
    bool operator==(const State &o) const {
        return x == o.x && y == o.y && inv == o.inv && broke == o.broke && taken == o.taken && ev == o.ev;
    }
    uint64_t hash() const {
        uint64_t h = mix64(mix64(mix64(0, (uint64_t)x), (uint64_t)y), (uint64_t)inv * 2 + broke);
        for (auto &t : taken) h = mix64(mix64(h, (uint64_t)t.first), (uint64_t)t.second);
        h = mix64(h, (uint64_t)ev.size());
        for (auto &e : ev) h = mix64(mix64(mix64(h, (uint64_t)e.x), (uint64_t)e.age), (uint64_t)e.k);
        return h;
    }
};

long long pkey(long long x, long long y) { return (x + (1LL << 20)) * (1LL << 21) + (y + (1LL << 20)); }

struct PType { bool allowed, timed; double r, nov; };

// ключ вида двери, как в Python: (t, inv, ds, ev, came) — без строк и кучи
struct TKey {
    long long v[6 + 3 * EvList::CAP];
    int n;
    bool operator==(const TKey &o) const {
        return n == o.n && std::equal(v, v + n, o.v);
    }
};
struct TKeyHash {
    size_t operator()(const TKey &k) const {
        uint64_t h = 0;
        for (int i = 0; i < k.n; ++i) h = mix64(h, (uint64_t)k.v[i]);
        return (size_t)h;
    }
};

bool get_d(PyObject *o, double *v) {
    *v = PyFloat_AsDouble(o);
    return !(*v == -1.0 && PyErr_Occurred());
}


// Что нужно ядру tview для клетки типа t с этим в руках (спрашивается у Python раз за шаг):
// модели, веса, номер попытки, счёт, честность опытов, «события ли», нужны ли биты и
// добавка «новизна типа + перепроверка» — всё, что внутри шага не меняется
struct TConst {
    PyObject *keep = nullptr;                    // кортеж ответа: держит модели и веса живыми
    const Model *fm = nullptr, *am = nullptr;
    const double *w = nullptr;
    long long n_t = 0;
    bool has_counts = false, skip = false, events = false, need = false;
    KV counts;
    double eff = 1.0, extra = 0.0;
};

struct Search {
    PyObject *ptype_cb, *sview_cb, *tview_cb, *effect_cb, *tconst_cb = nullptr;
    std::unordered_map<long long, TConst> tconsts;     // (t, inv) -> TConst (keep == nullptr: Python)
    KV last_on;
    bool has_last_on = false;
    std::unordered_map<long long, long long> grid;     // клетка -> тип (нет ключа — неизвестно)
    std::unordered_map<long long, double> mrew;        // награда клетки (доля от лучшей)
    std::unordered_map<long long, long long> seen;
    std::vector<PyObject *> invs;                      // что в руках: свои ссылки
    PyObject *inv_ids = nullptr;                       // frozenset -> номер
    std::unordered_map<long long, PType> ptypes;
    std::unordered_map<long long, std::array<double, 3>> scache;              // (t, inv)
    std::unordered_map<TKey, std::array<double, 6>, TKeyHash> tcache;
    std::unordered_map<long long, int> ecache;                                // (t, inv) -> inv
    std::unordered_map<long long, std::pair<bool, long long>> diff;           // (inv, ninv)
    ~Search() {
        for (auto o : invs) Py_DECREF(o);
        for (auto &kv : tconsts) Py_XDECREF(kv.second.keep);
        Py_XDECREF(inv_ids);
    }
    // TConst для (t, inv); nullptr — эту клетку считает Python (или ошибка: см. PyErr)
    const TConst *tconst(long long t, int inv) {
        long long key = t * 1000003LL + inv;
        auto it = tconsts.find(key);
        if (it != tconsts.end()) return it->second.keep ? &it->second : nullptr;
        TConst tc;
        if (tconst_cb && has_last_on) {
            PyObject *r = PyObject_CallFunction(tconst_cb, "LO", t, invs[inv]);
            if (!r) return nullptr;
            bool ok = false;
            if (r != Py_None && PyTuple_Check(r) && PyTuple_GET_SIZE(r) == 10) {
                PyObject *wb = PyTuple_GET_ITEM(r, 2), *pc = PyTuple_GET_ITEM(r, 4);
                tc.fm = (Model *)PyCapsule_GetPointer(PyTuple_GET_ITEM(r, 0), "asi.plan");
                tc.am = tc.fm ? (Model *)PyCapsule_GetPointer(PyTuple_GET_ITEM(r, 1), "asi.plan") : nullptr;
                ok = tc.am && PyBytes_Check(wb)
                     && (size_t)PyBytes_GET_SIZE(wb) == tc.am->hyps.size() * sizeof(double)
                     && get_ll(PyTuple_GET_ITEM(r, 3), &tc.n_t)
                     && (pc == Py_None || (PyDict_Check(pc) && to_kv(pc, &tc.counts)))
                     && get_d(PyTuple_GET_ITEM(r, 6), &tc.eff) && get_d(PyTuple_GET_ITEM(r, 9), &tc.extra);
                if (ok) {
                    tc.w = (const double *)PyBytes_AS_STRING(wb);
                    tc.has_counts = pc != Py_None;
                    tc.skip = PyObject_IsTrue(PyTuple_GET_ITEM(r, 5));
                    tc.events = PyObject_IsTrue(PyTuple_GET_ITEM(r, 7));
                    tc.need = PyObject_IsTrue(PyTuple_GET_ITEM(r, 8));
                }
            }
            if (PyErr_Occurred()) { Py_DECREF(r); return nullptr; }
            if (ok) tc.keep = r;
            else Py_DECREF(r);
        }
        auto ins = tconsts.emplace(key, std::move(tc)).first;
        return ins->second.keep ? &ins->second : nullptr;
    }
    int intern(PyObject *inv) {
        PyObject *id = PyDict_GetItemWithError(inv_ids, inv);
        if (id) return (int)PyLong_AsLong(id);
        if (PyErr_Occurred()) return -1;
        PyObject *n = PyLong_FromSsize_t((Py_ssize_t)invs.size());
        if (!n || PyDict_SetItem(inv_ids, inv, n) < 0) { Py_XDECREF(n); return -1; }
        Py_DECREF(n);
        Py_INCREF(inv);
        invs.push_back(inv);
        return (int)invs.size() - 1;
    }
};

bool fill_grid(PyObject *d, std::unordered_map<long long, long long> &g, bool none_ok) {
    PyObject *k, *v;
    Py_ssize_t pos = 0;
    while (PyDict_Next(d, &pos, &k, &v)) {
        long long x, y, t;
        if (!PyTuple_Check(k) || PyTuple_GET_SIZE(k) != 2 || !get_ll(PyTuple_GET_ITEM(k, 0), &x)
            || !get_ll(PyTuple_GET_ITEM(k, 1), &y))
            return false;
        if (v == Py_None && none_ok) continue;
        if (!get_ll(v, &t)) return false;
        g[pkey(x, y)] = t;
    }
    return true;
}

PyObject *ev_tuple(const EvList &ev, bool grammar) {
    if (ev.empty()) Py_RETURN_NONE;
    if (!grammar) return Py_BuildValue("(LL)", ev[0].x, ev[0].age);
    PyObject *t = PyTuple_New((Py_ssize_t)ev.size());
    if (!t) return nullptr;
    for (size_t i = 0; i < ev.size(); ++i) {
        PyObject *e = Py_BuildValue("(LLL)", ev[i].x, ev[i].age, ev[i].k);
        if (!e) { Py_DECREF(t); return nullptr; }
        PyTuple_SET_ITEM(t, (Py_ssize_t)i, e);
    }
    return t;
}

// search(x, y, inv, view, map, reward_at, top, seen, now, stale, horizon, think, trail, drop,
//        drop_here, grammar, compose, max_wait, slots, count, stay, trig, breakers,
//        ptype, sview, tview, effect[, ev0, tconst, last_on, curve, stale_n]) -> байты
//        кандидатов (по 15 чисел double; последнее — 1, если путь наступил на клетку из
//        breakers: закрыл открытую дверь).
//        ev0 — события в начале плана (настоящие недавние нажатия: (x, age, 0)) или None;
//        tconst(t, inv) — постоянные клетки с правилом во времени (см. TConst) или None:
//        тогда вид двери считается здесь же, без вызова tview (last_on — память событий);
//        curve — выученный интерес к месту по корзинам перерыва (revisit.py) или None:
//        «когда видел» переводится здесь, как Revisit.seen_for_plan (stale_n — stale)
PyObject *py_search(PyObject *, PyObject *args) {
    long long x0, y0, top, now, horizon, think, max_wait, slots, count_max, stay;
    double stale_k;
    int trail, drop, drop_here, grammar, compose;
    PyObject *inv0, *view, *mp, *rat, *seen, *trig, *brk, *ev0 = Py_None, *tc = Py_None,
             *plast = Py_None, *curve = Py_None;
    double stale_n = 0.0;
    Search S;
    if (!PyArg_ParseTuple(args, "LLOOOOLOLdLLpppppLLLLOOOOOO|OOOOd", &x0, &y0, &inv0, &view, &mp, &rat,
                          &top, &seen, &now, &stale_k, &horizon, &think, &trail, &drop, &drop_here,
                          &grammar, &compose, &max_wait, &slots, &count_max, &stay, &trig, &brk,
                          &S.ptype_cb, &S.sview_cb, &S.tview_cb, &S.effect_cb, &ev0, &tc, &plast, &curve,
                          &stale_n))
        return nullptr;
    if (tc != Py_None) {
        if (!PyDict_Check(plast)) { PyErr_SetString(PyExc_TypeError, "search: last_on"); return nullptr; }
        S.tconst_cb = tc;
        S.has_last_on = to_kv(plast, &S.last_on);   // нечисловые ключи — tview через Python
    }
    std::vector<double> cv;
    if (curve != Py_None) {
        PyObject *seq = PySequence_Fast(curve, "search: curve");
        if (!seq) return nullptr;
        for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(seq); ++i) {
            double v;
            if (!get_d(PySequence_Fast_GET_ITEM(seq, i), &v)) { Py_DECREF(seq); return nullptr; }
            cv.push_back(v);
        }
        Py_DECREF(seq);
        if (cv.empty()) { PyErr_SetString(PyExc_ValueError, "search: curve"); return nullptr; }
    }
    if (!PyDict_Check(view) || !PyDict_Check(mp) || !PyDict_Check(rat) || !PyDict_Check(seen)
        || !PyAnySet_Check(trig) || !PyAnySet_Check(brk) || !PyAnySet_Check(inv0)) {
        PyErr_SetString(PyExc_TypeError, "search: неверные типы");
        return nullptr;
    }
    S.inv_ids = PyDict_New();
    if (!S.inv_ids) return nullptr;
    // view.get(p, map.get(p)): сначала карта, потом то, что вижу сейчас
    if (!fill_grid(mp, S.grid, true) || !fill_grid(view, S.grid, true)) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "search: клетки");
        return nullptr;
    }
    {
        std::unordered_map<long long, long long> r;
        if (!fill_grid(rat, r, false) || !fill_grid(seen, S.seen, false)) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "search: память мест");
            return nullptr;
        }
        for (auto &kv : r) S.mrew[kv.first] = top ? (double)kv.second / (double)top : 0.0;
        if (!cv.empty())                           // как Revisit.seen_for_plan
            for (auto &kv : S.seen) {
                long long g = now - kv.second;
                if (g < 2) continue;
                long long b = std::min((long long)cv.size() - 1, (long long)(63 - __builtin_clzll((unsigned long long)g)));
                kv.second = now - (long long)std::nearbyint(cv[(size_t)b] * stale_n);
            }
    }
    std::vector<long long> trig_v, brk_v;
    for (auto pr : {std::make_pair(trig, &trig_v), std::make_pair(brk, &brk_v)}) {
        PyObject *it = PyObject_GetIter(pr.first), *o;
        if (!it) return nullptr;
        while ((o = PyIter_Next(it))) {
            long long v;
            bool ok = get_ll(o, &v);
            Py_DECREF(o);
            if (!ok) { Py_DECREF(it); PyErr_SetString(PyExc_TypeError, "trig"); return nullptr; }
            pr.second->push_back(v);
        }
        Py_DECREF(it);
        if (PyErr_Occurred()) return nullptr;
    }
    auto in_trig = [&](long long t) { return std::find(trig_v.begin(), trig_v.end(), t) != trig_v.end(); };
    // наступить сюда — закрыть дверь, которая сейчас (по модели) открыта
    auto in_brk = [&](long long t) { return std::find(brk_v.begin(), brk_v.end(), t) != brk_v.end(); };

    std::deque<State> states;                      // deque: ссылки живут, пока он растёт
    std::vector<long long> dist;
    std::vector<int> first;                        // -1 — ещё ни одного шага
    // состояние -> номер: хеш -> первый номер, дальше цепочка (одинаковый хеш — сравнить)
    std::unordered_map<uint64_t, int> index;
    std::vector<int> chain;
    auto known = [&](const State &n, uint64_t h) {
        auto it = index.find(h);
        for (int i = it == index.end() ? -1 : it->second; i >= 0; i = chain[(size_t)i])
            if (states[(size_t)i] == n) return true;
        return false;
    };
    std::deque<int> q;
    std::vector<double> cand;
    auto add_cand = [&](std::initializer_list<double> v) { cand.insert(cand.end(), v); };

    State st;
    st.x = x0; st.y = y0;
    st.inv = S.intern(inv0);
    if (st.inv < 0) return nullptr;
    if (ev0 != Py_None) {                          // план начинается с настоящей памяти
        if (!grammar || !PyTuple_Check(ev0)) { PyErr_SetString(PyExc_TypeError, "search: ev0"); return nullptr; }
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(ev0); ++i) {
            PyObject *e = PyTuple_GET_ITEM(ev0, i);
            Ev v;
            if (!PyTuple_Check(e) || PyTuple_GET_SIZE(e) != 3 || !get_ll(PyTuple_GET_ITEM(e, 0), &v.x)
                || !get_ll(PyTuple_GET_ITEM(e, 1), &v.age) || !get_ll(PyTuple_GET_ITEM(e, 2), &v.k)) {
                if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "search: ev0");
                return nullptr;
            }
            if (!st.ev.push_back(v)) { PyErr_SetString(PyExc_ValueError, "search: ev0"); return nullptr; }
        }
        if ((long long)st.ev.size() > slots) { PyErr_SetString(PyExc_ValueError, "search: ev0 > slots"); return nullptr; }
    }
    if (slots < 0 || slots >= EvList::CAP) { PyErr_SetString(PyExc_ValueError, "search: slots"); return nullptr; }
    index[st.hash()] = 0;
    chain.push_back(-1);
    states.push_back(st); dist.push_back(0); first.push_back(-1);
    q.push_back(0);
    const int DX[4] = {-1, 1, 0, 0}, DY[4] = {0, 0, -1, 1};

    while (!q.empty()) {
        int si = q.front();
        q.pop_front();
        const State &s = states[si];
        long long ds = dist[si];
        int fs = first[si];
        auto type_at = [&](long long px, long long py, long long *t) -> bool {
            long long k = pkey(px, py);
            for (auto &tk : s.taken)
                if (tk.first == k) { *t = tk.second; return true; }
            auto g = S.grid.find(k);
            if (g == S.grid.end()) return false;
            *t = g->second;
            return true;
        };
        bool has_came = false;
        long long came = 0;
        if (trail && ds > 0) has_came = type_at(s.x, s.y, &came);
        for (int a = 0; a < 4; ++a) {
            long long px = s.x + DX[a], py = s.y + DY[a];
            long long fa = fs < 0 ? a : fs;
            long long d = ds + 1;
            long long pk = pkey(px, py);
            auto mi = S.mrew.find(pk);
            double m = mi == S.mrew.end() ? 0.0 : mi->second;
            long long t;
            if (!type_at(px, py, &t)) {
                add_cand({(double)fa, (double)d, 0.0, 0.0, 1.0, 0.0, m, 0.0, 1.0, 0.5, -1.0, 0.0,
                          (double)px, (double)py, s.broke ? 1.0 : 0.0});
                continue;
            }
            auto pi = S.ptypes.find(t);
            if (pi == S.ptypes.end()) {
                PyObject *r = PyObject_CallFunction(S.ptype_cb, "L", t);
                if (!r) return nullptr;
                PType pt{};
                int ok = PyTuple_Check(r) && PyTuple_GET_SIZE(r) == 4;
                if (ok) {
                    pt.allowed = PyObject_IsTrue(PyTuple_GET_ITEM(r, 0));
                    pt.timed = PyObject_IsTrue(PyTuple_GET_ITEM(r, 1));
                    ok = get_d(PyTuple_GET_ITEM(r, 2), &pt.r) && get_d(PyTuple_GET_ITEM(r, 3), &pt.nov);
                }
                Py_DECREF(r);
                if (!ok) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "ptype"); return nullptr; }
                pi = S.ptypes.emplace(t, pt).first;
            }
            const PType &ptp = pi->second;
            if (!ptp.allowed) continue;
            double pm, unsure, ig, raw = 0.0;
            if (ptp.timed) {
                // ключ, как в Python: (t, inv, ds, ev, came) — клетка и taken в нём не участвуют
                TKey key;
                {
                    long long *v = key.v;
                    *v++ = t; *v++ = (long long)s.inv; *v++ = ds; *v++ = has_came ? 1 : 0; *v++ = came;
                    *v++ = (long long)s.ev.size();
                    for (auto &e : s.ev) { *v++ = e.x; *v++ = e.age; *v++ = e.k; }
                    key.n = (int)(v - key.v);
                }
                auto ti = S.tcache.find(key);
                if (ti == S.tcache.end()) {
                    const TConst *tcv = S.tconst(t, s.inv);
                    if (!tcv && PyErr_Occurred()) return nullptr;
                    if (tcv) {                         // всё здесь: как tview + _timed_tail
                        KV last = S.last_on, counts = tcv->counts;
                        int mode;
                        long long cost;
                        double p, raw;
                        bool u;
                        if (tview_core(*tcv->fm, *tcv->am, tcv->w, S.invs[s.inv], now, ds + 1, ds, tcv->n_t,
                                       last, has_came, came, tcv->has_counts ? &counts : nullptr, s.ev,
                                       grammar, t, max_wait, tcv->skip, &mode, &cost, &p, &u, &raw)) {
                            double real = raw * tcv->eff;
                            bool uns = tcv->events ? real > 0.05 : u;
                            double ig = tcv->need ? real : 0.0;
                            if (tcv->need) ig += tcv->extra;
                            ti = S.tcache.emplace(key, std::array<double, 6>{(double)mode, (double)cost, p,
                                                                             uns ? 1.0 : 0.0, raw, ig}).first;
                        } else if (PyErr_Occurred()) {
                            return nullptr;
                        }
                    }
                }
                if (ti == S.tcache.end()) {
                    PyObject *evo = ev_tuple(s.ev, grammar);
                    if (!evo) return nullptr;
                    PyObject *co = has_came ? PyLong_FromLongLong(came) : (Py_INCREF(Py_None), Py_None);
                    PyObject *r = PyObject_CallFunction(S.tview_cb, "LOLOO", t, S.invs[s.inv], ds, evo, co);
                    Py_DECREF(evo);
                    Py_DECREF(co);
                    if (!r) return nullptr;
                    std::array<double, 6> v{};
                    int ok = PyTuple_Check(r) && PyTuple_GET_SIZE(r) == 6;
                    for (int i = 0; ok && i < 6; ++i) {
                        PyObject *o = PyTuple_GET_ITEM(r, i);
                        if (i == 3) v[i] = PyObject_IsTrue(o) ? 1.0 : 0.0;
                        else ok = get_d(o, &v[i]);
                    }
                    Py_DECREF(r);
                    if (!ok) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "tview"); return nullptr; }
                    ti = S.tcache.emplace(key, v).first;
                }
                const auto &v = ti->second;        // режим, цена, p, unsure, raw, ig
                long long cost = (long long)v[1];
                pm = v[2]; unsure = v[3]; raw = v[4]; ig = v[5];
                if (cost) {
                    d += cost;
                    if (fs < 0) fa = (v[0] == 1.0) ? stay : a;
                }
            } else {
                long long ck = t * 1000003LL + s.inv;
                auto ci = S.scache.find(ck);
                if (ci == S.scache.end()) {
                    PyObject *r = PyObject_CallFunction(S.sview_cb, "LO", t, S.invs[s.inv]);
                    if (!r) return nullptr;
                    std::array<double, 3> v{};
                    int ok = PyTuple_Check(r) && PyTuple_GET_SIZE(r) == 3;
                    if (ok) {
                        ok = get_d(PyTuple_GET_ITEM(r, 0), &v[0]) && get_d(PyTuple_GET_ITEM(r, 2), &v[2]);
                        v[1] = PyObject_IsTrue(PyTuple_GET_ITEM(r, 1)) ? 1.0 : 0.0;
                    }
                    Py_DECREF(r);
                    if (!ok) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "sview"); return nullptr; }
                    ci = S.scache.emplace(ck, v).first;
                }
                pm = ci->second[0]; unsure = ci->second[1]; ig = ci->second[2];
            }
            double stale = 0.0;
            if (pm > 0.5) {
                long long ek = t * 1000003LL + s.inv;
                auto ei = S.ecache.find(ek);
                if (ei == S.ecache.end()) {
                    PyObject *r = PyObject_CallFunction(S.effect_cb, "LO", t, S.invs[s.inv]);
                    if (!r) return nullptr;
                    int id = PyAnySet_Check(r) ? S.intern(r) : -1;
                    Py_DECREF(r);
                    if (id < 0) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "effect"); return nullptr; }
                    ei = S.ecache.emplace(ek, id).first;
                }
                int ninv = ei->second;
                EvList nev;
                if (grammar) {
                    long long again = 0;
                    bool tt = in_trig(t);
                    for (auto &e : s.ev) {
                        if (e.x == t && tt) { again = e.k; continue; }
                        if (e.age + d - ds <= max_wait) nev.push_back({e.x, e.age + d - ds, e.k});
                        // настоящее (k = 0) состарилось — дальше точнее память last_on
                        else if (compose && e.k > 0) nev.push_back({e.x, max_wait + 1, e.k});
                    }
                    if (tt) nev.push_front(Ev{t, 0, std::min(count_max, again + 1)});
                    nev.truncate(slots);
                } else if (in_trig(t)) {
                    nev.push_back({t, 0, 0});
                } else if (!s.ev.empty() && s.ev[0].age + d - ds <= max_wait) {
                    nev.push_back({s.ev[0].x, s.ev[0].age + d - ds, 0});
                } else if (!s.ev.empty() && compose) {
                    nev.push_back({s.ev[0].x, max_wait + 1, 0});
                }
                // что изменилось в руках: (появилось новое?, наименьшее ушедшее)
                long long dk = (long long)s.inv * 1000003LL + ninv;
                auto di = S.diff.find(dk);
                if (di == S.diff.end()) {
                    PyObject *gain = PyNumber_Subtract(S.invs[ninv], S.invs[s.inv]);
                    PyObject *lost = gain ? PyNumber_Subtract(S.invs[s.inv], S.invs[ninv]) : nullptr;
                    if (!lost) { Py_XDECREF(gain); return nullptr; }
                    bool g = PySet_GET_SIZE(gain) > 0;
                    long long lmin = 0;
                    bool have = false;
                    PyObject *it = PyObject_GetIter(lost), *o;
                    while (it && (o = PyIter_Next(it))) {
                        long long v;
                        bool ok = get_ll(o, &v);
                        Py_DECREF(o);
                        if (!ok) { Py_DECREF(it); Py_DECREF(gain); Py_DECREF(lost); PyErr_SetString(PyExc_TypeError, "inv"); return nullptr; }
                        if (!have || v < lmin) { lmin = v; have = true; }
                    }
                    Py_XDECREF(it);
                    Py_DECREF(gain);
                    Py_DECREF(lost);
                    if (PyErr_Occurred()) return nullptr;
                    di = S.diff.emplace(dk, std::make_pair(g, have ? lmin : -1)).first;
                }
                State ns;
                ns.x = px; ns.y = py; ns.inv = ninv; ns.ev = nev;
                ns.broke = s.broke || in_brk(t);
                ns.taken = s.taken;
                if (di->second.first) {
                    long long k = 0;
                    if (drop && di->second.second >= 0 && drop_here) k = di->second.second;
                    bool found = false;
                    for (auto &tk : ns.taken)
                        if (tk.first == pk) { if (drop) tk.second = k; found = true; }
                    if (!found) {
                        ns.taken.push_back({pk, drop ? k : 0});
                        std::sort(ns.taken.begin(), ns.taken.end());
                    }
                }
                auto se = S.seen.find(pk);
                stale = std::min(1.0, (double)(now - (se == S.seen.end() ? 0 : se->second)) / stale_k);
                if (ds < horizon && !(think && (long long)states.size() >= think)) {
                    uint64_t h = ns.hash();
                    if (!known(ns, h)) {
                        auto ins = index.emplace(h, (int)states.size());
                        chain.push_back(ins.second ? -1 : ins.first->second);
                        if (!ins.second) ins.first->second = (int)states.size();
                        states.push_back(std::move(ns));
                        dist.push_back(d);
                        first.push_back((int)fa);
                        q.push_back((int)states.size() - 1);
                    }
                }
            }
            add_cand({(double)fa, (double)d, ptp.r, unsure, 0.0, stale, m, ig, ptp.nov, pm, (double)t, raw,
                      (double)px, (double)py, (s.broke || in_brk(t)) ? 1.0 : 0.0});
        }
    }
    return PyBytes_FromStringAndSize((const char *)cand.data(), (Py_ssize_t)(cand.size() * sizeof(double)));
}

PyMethodDef methods[] = {
    {"compile", py_compile, METH_VARARGS, "скомпилировать короткий список гипотез"},
    {"predict", py_predict, METH_VARARGS, "предсказание (как Passability.predict)"},
    {"scan", py_scan, METH_VARARGS, "ждать/толкать (как цикл в _timed_view)"},
    {"gain", py_gain, METH_VARARGS, "биты от попытки (как Passability.info_gain)"},
    {"tview", py_tview, METH_VARARGS, "вид двери во времени (как CausalAgent._timed_view)"},
    {"search", py_search, METH_VARARGS, "поиск плана (как цикл в CausalAgent.act)"},
    {nullptr, nullptr, 0, nullptr}};

PyModuleDef module = {PyModuleDef_HEAD_INIT, "_plan", "Быстрое ядро плана", -1, methods, nullptr, nullptr, nullptr, nullptr};

}  // namespace

PyMODINIT_FUNC PyInit__plan(void) { return PyModule_Create(&module); }
