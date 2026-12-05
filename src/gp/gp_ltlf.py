"""
GP (DEAP) per generare formule LTLf il più possibile "ortogonali" tra loro.

Per "ortogonale" intendo semanticamente diversa: lo misuro verificando che
le formule abbiano un basso overlap (bassa correlazione) dei rispettivi sat-set
su un pool condiviso di tracce finite (la "firma semantica" della formula).

Pipeline che eseguo in questo script:
 1. Round di GP: ad ogni round evolvo una popolazione la cui fitness penalizza
    la similarità rispetto alle formule già presenti nell'archivio globale.
 2. Seleziono in modo greedy le migliori formule mutuamente ortogonali e le aggiungo
    all'archivio.
 3. Genero gli split train/val/test/ood riusando lo stesso formato JSON della
    pipeline standard (`generate_dataset.py`).
"""

import argparse
import json
import os
import random
import sys
import time

# Sistemo il PYTHONPATH in modo da poter lanciare lo script sia dalla root sia da src/gp/
GP_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.dirname(GP_DIR)
BASE_DIR = os.path.dirname(SRC_DIR)
for p in [BASE_DIR, SRC_DIR, GP_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
from deap import base, creator, gp, tools

# Faccio lavorare il generatore su 4 proposizioni atomiche fisse (p0..p3).
# Uso tracce di lunghezza minima 3 così gli operatori temporali (X, F, G, U)
# non collassano quasi sempre su comportamenti banali da 1-2 passi.
AP = ["p0", "p1", "p2", "p3"]
MIN_LEN = 3   # lunghezza minima delle tracce predefinita
MAX_LEN = 20  # lunghezza massima delle tracce (passi temporali), estendibile da CLI (es. 100)


# ----------------------------------------------------------------------
# 1. Pool di tracce (stessa distribuzione di random_trace in generate_dataset)
# ----------------------------------------------------------------------
def make_trace_pool(n, rng, min_len=MIN_LEN, max_len=MAX_LEN, n_ap=len(AP)):
    """Costruisco un pool di n tracce casuali rappresentato in forma tensoriale.

    Ritorna:
        vals: array bool [n, max_len, n_ap] con i valori di verità di ciascun atomo.
        valid: array bool [n, max_len] dove valid[t, i] == True indica che la
               traccia t è ancora attiva al passo i (gestisce il padding di lunghezze variabili).
    """
    # Ogni atomo in ogni istante è campionato con Bernoulli(0.5) indipendente
    vals = rng.random((n, max_len, n_ap)) > 0.5
    lens = rng.integers(min_len, max_len + 1, size=n)
    valid = np.arange(max_len)[None, :] < lens[:, None]
    return vals, valid


# ----------------------------------------------------------------------
# 2. Semantica LTLf vettorizzata su tutte le tracce
#    Ogni nodo -> array bool [n_tracce, L]: res[t, i] = (trace_t, i |= f)
# ----------------------------------------------------------------------
def sem(node, vals, valid):
    """Valuto ricorsivamente (bottom-up) una formula LTLf su tutto il pool in parallelo.

    Invece di invocare l'automa Spot ad ogni valutazione di fitness (troppo lento
    nel loop evolutivo), calcolo la semantica LTLf su tracce finite direttamente
    con operazioni vettoriali NumPy sull'intero tensore [n, L].
    """
    op = node[0]
    n, L = valid.shape

    # Casi base booleani: maschero sempre con `valid` così gli slot di padding restano False
    if op == "ap":
        return vals[:, :, node[1]] & valid
    if op == "NOT":
        return ~sem(node[1], vals, valid) & valid
    if op == "AND":
        return sem(node[1], vals, valid) & sem(node[2], vals, valid)
    if op == "OR":
        return sem(node[1], vals, valid) | sem(node[2], vals, valid)
    if op == "IMPL":
        a, b = sem(node[1], vals, valid), sem(node[2], vals, valid)
        return (~a | b) & valid

    # Operatori temporali: li calcolo con una scansione all'indietro (da L-1 a 0),
    # perché su tracce finite il valore al passo i dipende dallo stato al passo i+1.
    a = sem(node[1], vals, valid)
    b = sem(node[2], vals, valid) if op == "U" else None
    res = np.zeros((n, L), dtype=bool)
    nxt = np.zeros(n, dtype=bool)        # valore della sottoformula al passo i+1 (False oltre la fine)
    nxt_valid = np.zeros(n, dtype=bool)  # True solo se il passo i+1 esiste nella traccia

    for i in range(L - 1, -1, -1):
        v = valid[:, i]
        if op == "X":
            # Uso strong next (X[!]): richiede che esista il passo successivo i+1 e che valga a[i+1]
            cur = nxt_valid & _nxt_val(a, i, L)
        elif op == "F":
            # Eventually su traccia finita: vale ora oppure in qualche passo futuro valido
            cur = v & (a[:, i] | nxt)
        elif op == "G":
            # Globally su traccia finita: vale ora e fino alla fine; sull'ultimo passo (~nxt_valid) basta a[i]
            cur = v & a[:, i] & (~nxt_valid | nxt)
        elif op == "U":
            # Until forte: b vale ora oppure (a vale ora e U continua al passo successivo)
            cur = v & (b[:, i] | (a[:, i] & nxt))
        else:
            raise ValueError(op)
        res[:, i] = cur
        nxt, nxt_valid = cur, v
    return res


def _nxt_val(a, i, L):
    """Restituisco la colonna al passo i+1, oppure tutto False se siamo già al bordo L-1."""
    return a[:, i + 1] if i + 1 < L else np.zeros(a.shape[0], dtype=bool)


def signature(node, vals, valid):
    """Estraggo la firma semantica booleana valutando la formula all'istante iniziale t=0."""
    return sem(node, vals, valid)[:, 0]


# ----------------------------------------------------------------------
# 3. Conversione albero DEAP -> tupla annidata -> stringa Spot
# ----------------------------------------------------------------------
def to_nested(ind):
    """Converto l'albero piatto prefisso di DEAP in una tupla annidata più comoda da valutare."""
    def rec(i):
        node = ind[i]
        if node.arity == 0:
            return ("ap", AP.index(node.name)), i + 1
        children, j = [], i + 1
        for _ in range(node.arity):
            c, j = rec(j)
            children.append(c)
        return (node.name, *children), j
    return rec(0)[0]


def to_spot_str(node):
    """Serializzo la tupla annidata nella sintassi testuale esatta compatibile con Spot.

    Metto parentesi esplicite attorno a ogni operatore per evitare qualsiasi ambiguità
    di precedenza e uso esplicitamente `X[!]` per lo strong next della semantica LTLf.
    """
    op = node[0]
    if op == "ap":
        return AP[node[1]]
    if op == "NOT":
        return f"!({to_spot_str(node[1])})"
    if op == "AND":
        return f"({to_spot_str(node[1])} & {to_spot_str(node[2])})"
    if op == "OR":
        return f"({to_spot_str(node[1])} | {to_spot_str(node[2])})"
    if op == "IMPL":
        return f"({to_spot_str(node[1])} -> {to_spot_str(node[2])})"
    if op == "X":
        return f"X[!]({to_spot_str(node[1])})"  # strong next (LTLf)
    if op in ("F", "G"):
        return f"{op}({to_spot_str(node[1])})"
    if op == "U":
        return f"({to_spot_str(node[1])} U {to_spot_str(node[2])})"
    raise ValueError(op)


# ----------------------------------------------------------------------
# 4. Similarità tra firme
# ----------------------------------------------------------------------
def similarity(sig, archive):
    """Calcolo la massima correlazione phi assoluta |phi| rispetto a tutto l'archivio.

    Scelgo |phi| invece di Jaccard perché:
    - Non penalizza in modo asimmetrico formule dense (sat_rate > 0.5) o rare.
    - |phi| = 0 indica indipendenza statistica tra i comportamenti sulle tracce.
    - |phi| = 1 cattura sia l'equivalenza empirica (phi = +1) sia la negazione
      logica esatta (phi = -1), così evito di tenere sia f che !f come se fossero diverse.
    """
    sig = np.asarray(sig, dtype=bool)
    archive = np.asarray(archive, dtype=bool)

    if archive.size == 0:
        return 0.0

    if sig.ndim != 1 or archive.ndim != 2:
        raise ValueError("Expected sig[T] and archive[K, T].")

    if sig.size == 0 or archive.shape[1] != sig.size:
        raise ValueError("Signatures must have the same non-zero length.")

    # Gestisco subito identità esatta e negazione esatta per sicurezza numerica
    is_identical = np.all(archive == sig[None, :], axis=1)
    is_opposite = np.all(archive == (~sig)[None, :], axis=1)

    total = float(sig.size)
    inter = np.count_nonzero(archive & sig[None, :], axis=1).astype(float)
    archive_pos = archive.sum(axis=1, dtype=float)
    sig_pos = float(sig.sum())

    numerator = inter * total - archive_pos * sig_pos
    denominator = np.sqrt(
        archive_pos * (total - archive_pos)
        * sig_pos * (total - sig_pos)
    )

    # Se una formula è costante sul pool (denominatore == 0) evito NaN ponendo phi = 0
    phi = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator > 0,
    )

    scores = np.where(is_identical | is_opposite, 1.0, np.abs(phi))
    return float(np.clip(scores.max(), 0.0, 1.0))


# ----------------------------------------------------------------------
# 5. Setup DEAP
# ----------------------------------------------------------------------
def build_pset():
    """Definisco la grammatica LTLf per DEAP.

    Le funzioni passate alle primitive sono dei placeholder (lambda identità) perché
    non eseguo mai l'albero GP direttamente come codice Python: uso i nomi dei nodi
    solo per ricostruire l'AST con to_nested() e valutarlo con sem().
    """
    pset = gp.PrimitiveSet("LTLF", 0)
    # I nomi dei nodi devono corrispondere esattamente a quelli gestiti in sem() e to_spot_str()
    pset.addPrimitive(lambda a: a, 1, name="NOT")
    pset.addPrimitive(lambda a: a, 1, name="X")
    pset.addPrimitive(lambda a: a, 1, name="F")
    pset.addPrimitive(lambda a: a, 1, name="G")
    pset.addPrimitive(lambda a, b: a, 2, name="AND")
    pset.addPrimitive(lambda a, b: a, 2, name="OR")
    pset.addPrimitive(lambda a, b: a, 2, name="IMPL")
    pset.addPrimitive(lambda a, b: a, 2, name="U")
    for p in AP:
        pset.addTerminal(p, name=p)
    return pset


def setup_toolbox(pset, max_height):
    """Configuro gli operatori genetici DEAP e il vincolo anti-bloat sull'altezza."""
    # Uso un solo obiettivo escalare: massimizzare ortogonalità e qualità della formula
    if not hasattr(creator, "FitnessMax"):
        creator.create("FitnessMax", base.Fitness, weights=(1.0,))
        creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMax)

    tb = base.Toolbox()
    tb.register("expr", gp.genHalfAndHalf, pset=pset, min_=1, max_=4)
    tb.register("individual", tools.initIterate, creator.Individual, tb.expr)
    tb.register("population", tools.initRepeat, list, tb.individual)
    tb.register("select", tools.selTournament, tournsize=3)
    tb.register("mate", gp.cxOnePoint)
    tb.register("expr_mut", gp.genFull, min_=0, max_=2)
    tb.register("mutate", gp.mutUniform, expr=tb.expr_mut, pset=pset)
    # Decorando crossover e mutazione con staticLimit evito il code bloat durante le generazioni
    for name in ("mate", "mutate"):
        tb.decorate(name, gp.staticLimit(
            key=lambda ind: ind.height, max_value=max_height))
    return tb


# ----------------------------------------------------------------------
# 6. Fitness
# ----------------------------------------------------------------------
class Evaluator:
    """Valutatore locale con cache semantica e archivio incrementale delle formule accettate."""

    def __init__(self, vals, valid, size_penalty=0.003,
                 sat_lo=0.15, sat_hi=0.85):
        self.vals, self.valid = vals, valid
        self.size_penalty = size_penalty
        self.sat_lo, self.sat_hi = sat_lo, sat_hi
        self.archive = np.zeros((0, valid.shape[0]), dtype=bool)
        # Metto in cache stringa Spot -> firma booleana per non ricalcolare alberi già visti
        self.cache = {}

    def sig_of(self, ind):
        nested = to_nested(ind)
        s = to_spot_str(nested)
        if s not in self.cache:
            # Svuoto la cache se supera 50k entry così tengo sotto controllo la RAM
            if len(self.cache) >= 50000:
                self.cache.clear()
            self.cache[s] = signature(nested, self.vals, self.valid)
        return s, self.cache[s]

    def __call__(self, ind):
        _, sig = self.sig_of(ind)
        rate = sig.mean()
        # Penalizzo formule quasi sempre vere o quasi sempre false: sarebbero inutili
        # per il campionamento bilanciato di tracce pos/neg
        pen = 0.0
        if rate < self.sat_lo:
            pen += (self.sat_lo - rate) * 3
        if rate > self.sat_hi:
            pen += (rate - self.sat_hi) * 3
        sim = similarity(sig, self.archive)
        # Combino massimizzazione dell'ortogonalità (-sim), range sat valido e parsimonia sulla taglia
        return (-sim - pen - self.size_penalty * len(ind),)

    def add(self, sig):
        self.archive = np.vstack([self.archive, sig[None, :]])


def run_round(tb, ev, pop_size, n_gen, cxpb, mutpb, k_add, sim_thr, seen):
    """Eseguo un round completo di GP e ritorno fino a k_add nuove formule ortogonali."""
    pop = tb.population(n=pop_size)
    tb.register("evaluate", ev)
    for ind in pop:
        ind.fitness.values = ev(ind)

    for _ in range(n_gen):
        off = list(map(tb.clone, tb.select(pop, len(pop))))
        for a, b in zip(off[::2], off[1::2]):
            if random.random() < cxpb:
                tb.mate(a, b)
                del a.fitness.values, b.fitness.values
        for m in off:
            if random.random() < mutpb:
                tb.mutate(m)
                del m.fitness.values
        for ind in off:
            if not ind.fitness.valid:
                ind.fitness.values = ev(ind)
        # Elitismo: conservo sempre i 5 individui migliori della generazione precedente
        pop = tools.selBest(pop, 5) + off[:-5]

    # Selezione greedy: scorro dal migliore al peggiore e aggiorno ev.archive
    # immediatamente ad ogni inserimento, così garantisco ortogonalità anche tra
    # formule raccolte dentro lo stesso round
    added = []
    for ind in tools.selBest(pop, len(pop)):
        s, sig = ev.sig_of(ind)
        if s in seen:
            continue
        rate = sig.mean()
        if not (ev.sat_lo <= rate <= ev.sat_hi):
            continue
        if similarity(sig, ev.archive) > sim_thr:
            continue
        ev.add(sig)
        seen.add(s)
        added.append((s, len(ind)))
        if len(added) >= k_add:
            break
    return added


# ----------------------------------------------------------------------
# 7. Dataset (riusa le funzioni dello script originale)
# ----------------------------------------------------------------------
def sample_traces_fast(node, n_pos, n_neg, rng, min_len=MIN_LEN, max_len=MAX_LEN, batch_size=256, max_batches=20):
    """Campionamento veloce di tracce pos/neg usando il mio valutatore vettorizzato sem().

    Su formule complesse o orizzonti lunghi (es. max_len=100), compilare l'automa Spot
    per ogni formula è molto lento o rischia esplosione degli stati; qui valuto
    batch da 256 tracce alla volta in pochi millisecondi.
    """
    pos, neg = [], []
    for _ in range(max_batches):
        if len(pos) >= n_pos and len(neg) >= n_neg:
            break
        v, val = make_trace_pool(batch_size, rng, min_len=min_len, max_len=max_len)
        s = sem(node, v, val)[:, 0]
        for idx in range(batch_size):
            if s[idx] and len(pos) < n_pos:
                L = int(val[idx].sum())
                pos.append([{AP[j] for j in range(len(AP)) if v[idx, i, j]} for i in range(L)])
            elif (not s[idx]) and len(neg) < n_neg:
                L = int(val[idx].sum())
                neg.append([{AP[j] for j in range(len(AP)) if v[idx, i, j]} for i in range(L)])
            if len(pos) >= n_pos and len(neg) >= n_neg:
                break
    return pos, neg


def build_dataset(formulas, output_dir, traces_per_formula, seed, min_len=MIN_LEN, max_len=MAX_LEN, use_fast_sampler=True):
    """Costruisco gli split JSON train/val/test/ood con bilanciamento 50/50 pos/neg per formula.

    Per lo split OOD ordino le formule per dimensione dell'albero e tengo fuori
    l'ultimo 20% (le formule strutturalmente più grandi/complesse).
    """
    try:
        from generate_dataset import (build_dfa, sample_traces_for_formula,
                                      trace_to_str)
    except ImportError:
        try:
            from src.data.generate_dataset import (build_ltlf_oracle as build_dfa,
                                                   sample_traces_for_formula,
                                                   trace_to_str)
        except ImportError:
            from data.generate_dataset import (build_ltlf_oracle as build_dfa,
                                               sample_traces_for_formula,
                                               trace_to_str)
    random.seed(seed)
    rng = np.random.default_rng(seed)
    os.makedirs(output_dir, exist_ok=True)
    # Metto in OOD il 20% delle formule più grandi per testare la generalizzazione a complessità maggiori
    formulas = sorted(formulas, key=lambda x: x[1])
    cut = int(len(formulas) * 0.8)
    iid, ood = formulas[:cut], formulas[cut:]
    random.shuffle(iid)
    n = len(iid)
    splits = {"train": iid[:int(.8 * n)], "val": iid[int(.8 * n):int(.9 * n)],
              "test": iid[int(.9 * n):], "ood": ood}
    half = traces_per_formula // 2
    for name, fl in splits.items():
        data = []
        for f, size in fl:
            try:
                if use_fast_sampler:
                    nested = parse_back(f)
                    pos, neg = sample_traces_fast(nested, half, half, rng, min_len=min_len, max_len=max_len)
                else:
                    pos, neg = sample_traces_for_formula(build_dfa(f), half, half, min_len=min_len, max_len=max_len)
            except Exception as e:  # noqa: BLE001
                print(f"skip {f}: {e}")
                continue
            # Scarto la formula se non riesco a trovare almeno un esempio positivo e uno negativo
            if not pos or not neg:
                continue
            data += [{"formula": f, "trace": trace_to_str(t), "label": 1,
                      "depth": size} for t in pos]
            data += [{"formula": f, "trace": trace_to_str(t), "label": 0,
                      "depth": size} for t in neg]
        random.shuffle(data)
        with open(os.path.join(output_dir, f"{name}.json"), "w") as fp:
            json.dump(data, fp, indent=2)
        print(f"{name:5s}: {len(data)} esempi")


def verify_against_spot(formulas, vals, valid, n_check=100):
    """Controllo incrociato: verifico che il mio sem() concordi al 100% con l'oracolo DFA di Spot."""
    try:
        from generate_dataset import accepts_trace, build_dfa
    except ImportError:
        try:
            from src.data.generate_dataset import accepts_trace, build_ltlf_oracle as build_dfa
        except ImportError:
            from data.generate_dataset import accepts_trace, build_ltlf_oracle as build_dfa
    bad = 0
    total_checks = 0
    for f, _ in formulas[:20]:
        aut = build_dfa(f)
        nested = parse_back(f)
        sig = signature(nested, vals, valid)
        for t in range(min(n_check, valid.shape[0])):
            L = int(valid[t].sum())
            tr = [{AP[j] for j in range(len(AP)) if vals[t, i, j]}
                  for i in range(L)]
            total_checks += 1
            if accepts_trace(aut, tr) != bool(sig[t]):
                bad += 1
    print(f"[verify] disaccordi con Spot: {bad}/{total_checks}")


def parse_back(s):
    """Ri-parsifico una stringa formula via Spot per riottenere la tupla annidata usata da sem()."""
    from compare_datasets import spot_to_nested
    return spot_to_nested(s)


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-formulas", type=int, default=1000)
    ap.add_argument("--traces-per-formula", type=int, default=4)
    ap.add_argument("--min-len", type=int, default=MIN_LEN,
                    help="lunghezza minima delle tracce")
    ap.add_argument("--max-len", type=int, default=MAX_LEN,
                    help="lunghezza massima delle tracce (passi temporali)")
    ap.add_argument("--pool-size", type=int, default=512,
                    help="tracce usate per la firma semantica")
    ap.add_argument("--pop-size", type=int, default=200)
    ap.add_argument("--n-gen", type=int, default=15)
    ap.add_argument("--k-add", type=int, default=5, help="formule per round")
    ap.add_argument("--sim-thr", type=float, default=0.6,
                    help="soglia massima di similarità per entrare")
    ap.add_argument("--max-height", type=int, default=7,
                    help="altezza massima alberi GP (consigliato >= 7 per orizzonti lunghi)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-dir", type=str, default="data/data_gp")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--slow-spot-sampler", action="store_true",
                    help="usa l'oracolo Spot invece di sem() per il campionamento finale")
    args = ap.parse_args()

    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    vals, valid = make_trace_pool(args.pool_size, rng, min_len=args.min_len, max_len=args.max_len)

    pset = build_pset()
    tb = setup_toolbox(pset, args.max_height)
    ev = Evaluator(vals, valid)

    seen, formulas = set(), []
    t0, stall = time.perf_counter(), 0
    max_stall = 25
    # Continuo per round successivi finché raggiungo n_formulas o vado in stallo (saturazione)
    while len(formulas) < args.n_formulas and stall < max_stall:
        new = run_round(tb, ev, args.pop_size, args.n_gen, 0.7, 0.3,
                        args.k_add, args.sim_thr, seen)
        formulas += new
        stall = 0 if new else stall + 1
        print(f"formule={len(formulas):5d} (+{len(new)}) "
              f"t={time.perf_counter() - t0:.0f}s (stall={stall}/{max_stall})", flush=True)
        if stall % 5 == 0:
            import gc
            gc.collect()

    output_dir = args.output_dir if os.path.isabs(args.output_dir) else os.path.join(BASE_DIR, args.output_dir)

    formulas = formulas[:args.n_formulas]
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "formulas.json"), "w") as fp:
        json.dump(formulas, fp, indent=2)

    if args.verify:
        verify_against_spot(formulas, vals, valid)
    build_dataset(formulas, output_dir, args.traces_per_formula, args.seed,
                  min_len=args.min_len, max_len=args.max_len,
                  use_fast_sampler=not args.slow_spot_sampler)


if __name__ == "__main__":
    main()
