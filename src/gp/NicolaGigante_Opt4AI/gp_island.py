#!/usr/bin/env python3
"""
===============================================================================
gp_island.py - Algoritmo Genetico a Isole per Formule LTLf Ortogonali
===============================================================================

In questo script implemento un'architettura a Isole (Island Model / Coarse-Grained
Parallelism) per evolvere fino a 50k formule LTLf massimamente ortogonali tra loro.

Perché ho scelto questa architettura al posto di gp_ltlf.py singolo?
-------------------------------------------------------------------
1. Parallelismo reale su HPC:
   Invece di evolvere una sola popolazione su 1 core, faccio girare 8 popolazioni
   indipendenti ("isole"), ciascuna su un processo CPU dedicato, condividendo
   l'archivio globale in SharedMemory senza copie IPC ad ogni epoca.
2. Superamento della saturazione dello spazio (Speciation):
   Organizzo le 8 isole in 4 nicchie semantiche distinte (Safety, Liveness,
   Step Dynamics, Rare Triggers). Ognuna esplora una regione diversa dello spazio
   temporale, evitando che tutte le formule convergano sugli stessi pattern.
3. Topologia ad Anello Bipartito:
   - Scambio intra-nicchia frequente (tra isole gemelle per raffinare la nicchia).
   - Scambio inter-nicchia periodico (anello globale per favorire formule composite,
     es. combinare pattern Safety 'G' con Liveness 'F' per ottenere pattern Response).

Uso tipico:
  python src/gp/gp_island.py --n-formulas 5000 --max-len 100 --output-dir data/data_gp_island
"""

import argparse
import concurrent.futures
import json
import math
import os
import random
import sys
import time
from collections import Counter
from multiprocessing import shared_memory
from pathlib import Path

# Assicuro che la root del repository, src/ e gp/ siano sempre nel PYTHONPATH
GP_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.dirname(GP_DIR)
BASE_DIR = os.path.dirname(SRC_DIR)
for p in [BASE_DIR, SRC_DIR, GP_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
from deap import base, creator, gp, tools

# Riuso il valutatore vettorizzato e il generatore dataset già collaudati in gp_ltlf
from gp_ltlf import (
    AP,
    MAX_LEN,
    MIN_LEN,
    build_dataset,
    make_trace_pool,
    sample_traces_fast,
    sem,
    signature,
    to_nested,
    to_spot_str,
)


# -----------------------------------------------------------------------------
# 0. Normalizzazione e Similarità Vettorizzata BLAS (float32)
# -----------------------------------------------------------------------------
def normalize_signature(sig):
    """Converto una firma booleana in vettore float32 centrato a media 0 e norma L2 unitaria.

    Uso questo trucco algebrico perché la correlazione phi di due vettori booleani
    coincide esattamente con il prodotto scalare dei corrispondenti vettori centrati
    e normalizzati L2: in questo modo posso confrontare un candidato contro tutto
    l'archivio tramite una singola moltiplicazione matrice-vettore BLAS.

    Se la firma è degenere (tutti True o tutti False, norma ~ 0), restituisco un
    vettore nullo in float32 che verrà marcato subito come non valido.
    """
    v = np.asarray(sig, dtype=np.float32)
    v = v - v.mean()
    norm = float(np.linalg.norm(v))
    if norm < 1e-12:
        return np.zeros_like(v, dtype=np.float32)
    return (v / np.float32(norm)).astype(np.float32, copy=False)


def fast_similarity(sig_norm, archive_norm, count=None):
    """Calcolo la massima correlazione assoluta |phi| tramite prodotto matriciale BLAS.

    Restituisco 0.0 se l'archivio è ancora vuoto (count == 0).
    Se sig_norm è il vettore nullo (formula costante/degenere), forzo 1.0 invece di 0.0:
    altrimenti un vettore di zeri avrebbe prodotto scalare nullo e sembrerebbe
    falsamente ortogonale a tutto l'archivio!
    """
    n = archive_norm.shape[0] if count is None else count
    if n <= 0:
        return 0.0
    if not np.any(sig_norm):
        return 1.0
    return float(np.abs(archive_norm[:n] @ sig_norm).max())


# -----------------------------------------------------------------------------
# 1. Definizione delle Nicchie Semantiche
# -----------------------------------------------------------------------------
# Assegno a ogni coppia gemella di isole una "personalità" logica distinta:
# - sat_lo / sat_hi: fascia di soddisfacibilità accettabile sul pool di tracce.
# - favored: operatori che ricevono un piccolo bonus di fitness su quell'isola.
# Nota: le isole 6-7 ("Rare") esplorano formule molto selettive (sat 10%-35%),
# complementari alle formule più bilanciate delle altre nicchie.
NICHES = {
    0: {"name": "Safety-A",   "type": "safety",   "sat_lo": 0.25, "sat_hi": 0.85, "favored": ["G", "IMPL", "AND"]},
    1: {"name": "Safety-B",   "type": "safety",   "sat_lo": 0.25, "sat_hi": 0.85, "favored": ["G", "IMPL", "AND"]},
    2: {"name": "Liveness-A", "type": "liveness", "sat_lo": 0.20, "sat_hi": 0.80, "favored": ["F", "U", "OR"]},
    3: {"name": "Liveness-B", "type": "liveness", "sat_lo": 0.20, "sat_hi": 0.80, "favored": ["F", "U", "OR"]},
    4: {"name": "Step-A",     "type": "step",     "sat_lo": 0.20, "sat_hi": 0.80, "favored": ["X", "IMPL", "AND"]},
    5: {"name": "Step-B",     "type": "step",     "sat_lo": 0.20, "sat_hi": 0.80, "favored": ["X", "IMPL", "AND"]},
    6: {"name": "Rare-A",     "type": "rare",     "sat_lo": 0.10, "sat_hi": 0.35, "favored": ["AND", "NOT", "OR"]},
    7: {"name": "Rare-B",     "type": "rare",     "sat_lo": 0.10, "sat_hi": 0.35, "favored": ["AND", "NOT", "OR"]},
}


# -----------------------------------------------------------------------------
# 2. Configurazione DEAP Globale
# -----------------------------------------------------------------------------
def build_shared_pset():
    """Costruisco una grammatica LTLf unica condivisa da tutte le isole.

    Usando lo stesso PrimitiveSet ovunque garantisco che un individuo migrato
    dall'isola Safety all'isola Liveness possa incrociarsi via crossover senza
    incompatibilità di tipo. Le lambda servono solo come segnaposto per DEAP.
    """
    pset = gp.PrimitiveSet("LTLF", 0)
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


# Inizializzo i tipi DEAP una sola volta a livello di modulo per evitare warning
# di ridefinizione quando vengono importati o usati nei worker.
if not hasattr(creator, "FitnessMax"):
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
if not hasattr(creator, "Individual"):
    creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMax)


# -----------------------------------------------------------------------------
# 3. Valutatore Locale dell'Isola (Fitness Specialistica)
# -----------------------------------------------------------------------------
class IslandEvaluator:
    """Valutatore locale di una singola isola, che combina quattro segnali:
    1. Ortogonalità rispetto all'archivio globale letto in SharedMemory (via BLAS).
    2. Rispetto del range di soddisfacibilità tipico della nicchia.
    3. Piccolo bonus se compaiono gli operatori caratteristici della nicchia.
    4. Penalità sulla dimensione dell'albero per contenere il bloat.
    """

    def __init__(self, vals, valid, archive_view, archive_count, niche_cfg, size_penalty=0.003):
        self.vals = vals
        self.valid = valid
        self.archive_view = archive_view  # vista zero-copy float32 (K, T) in SharedMemory
        self.archive_count = archive_count
        self.cfg = niche_cfg
        self.size_penalty = size_penalty
        self.cache = {}

    def sig_of(self, ind):
        nested = to_nested(ind)
        s = to_spot_str(nested)
        if s not in self.cache:
            # Limito la cache locale dell'isola a 10.000 formule per mantenere bassa
            # l'impronta RAM moltiplicata sugli 8 processi worker
            if len(self.cache) >= 10000:
                self.cache.clear()
            sig = signature(nested, self.vals, self.valid)
            rate = float(sig.mean())
            sig_norm = normalize_signature(sig)
            self.cache[s] = (nested, rate, sig_norm)
        nested, rate, sig_norm = self.cache[s]
        return s, nested, rate, sig_norm

    def __call__(self, ind):
        _, _, rate, sig_norm = self.sig_of(ind)

        # Penalità di soddisfacibilità specifica della nicchia (peso 3.5 per forzare
        # la popolazione nella fascia di densità voluta)
        pen = 0.0
        if rate < self.cfg["sat_lo"]:
            pen += (self.cfg["sat_lo"] - rate) * 3.5
        if rate > self.cfg["sat_hi"]:
            pen += (rate - self.cfg["sat_hi"]) * 3.5

        # Bonus di nicchia: spingo l'isola a usare gli operatori della propria specializzazione;
        # controllo direttamente str(ind) per evitare una visita extra dell'AST
        bonus = 0.0
        tree_str = str(ind)
        for op in self.cfg["favored"]:
            if op in tree_str:
                bonus += 0.04

        # Penalità di similarità rispetto all'archivio globale (float32 BLAS)
        if not np.any(sig_norm):
            # Caso degenere (vettore costante tutti True o tutti False): lo penalizzo al massimo
            sim = 1.0
        else:
            sim = fast_similarity(sig_norm, self.archive_view, self.archive_count)

        # Fitness totale: massimizzo ortogonalità (-sim) e bonus di nicchia,
        # minimizzando penalità di saturazione e lunghezza dell'albero
        fitness = -sim - pen + bonus - (self.size_penalty * len(ind))
        return (fitness,)


# -----------------------------------------------------------------------------
# 4. Evoluzione di una Singola Isola (Funzione eseguita in parallelo)
# -----------------------------------------------------------------------------
def run_island_epoch(island_id, serialized_pop, shm_name, archive_shape, archive_count,
                     vals, valid, n_gen, pop_size, max_height, seed):
    """Eseguo un'epoca di evoluzione su una singola isola (processo worker separato).

    Mi aggancio in sola lettura al blocco SharedMemory dell'archivio globale (zero
    copie IPC), svolgo n_gen generazioni locali, estraggo i migliori candidati
    per l'archivio e serializzo la popolazione ordinata come stringhe DEAP.
    """
    random.seed(seed)

    niche_cfg = NICHES[island_id % len(NICHES)]
    pset = build_shared_pset()

    shm = shared_memory.SharedMemory(name=shm_name)
    full_archive = None
    archive_view = None
    evaluator = None
    tb = None

    try:
        # Mappo solo la porzione già popolata [0:archive_count] in sola lettura
        full_archive = np.ndarray(archive_shape, dtype=np.float32, buffer=shm.buf)
        full_archive.setflags(write=False)
        archive_view = full_archive[:archive_count]

        tb = base.Toolbox()
        tb.register("expr", gp.genHalfAndHalf, pset=pset, min_=1, max_=4)
        tb.register("individual", tools.initIterate, creator.Individual, tb.expr)
        tb.register("population", tools.initRepeat, list, tb.individual)
        tb.register("select", tools.selTournament, tournsize=3)
        tb.register("mate", gp.cxOnePoint)
        tb.register("expr_mut", gp.genFull, min_=0, max_=2)
        tb.register("mutate", gp.mutUniform, expr=tb.expr_mut, pset=pset)

        # Limite di altezza per evitare alberi spropositati su orizzonti temporali lunghi
        for op_name in ("mate", "mutate"):
            tb.decorate(op_name, gp.staticLimit(key=lambda ind: ind.height, max_value=max_height))

        evaluator = IslandEvaluator(vals, valid, archive_view, archive_count, niche_cfg)
        tb.register("evaluate", evaluator)

        # Ricostruisco la popolazione dalle stringhe passate dal Master: passo stringhe
        # invece di oggetti PrimitiveTree perché sono molto più snelle e sicure da picklare tra processi
        if serialized_pop:
            pop = []
            for s in serialized_pop:
                try:
                    ind = creator.Individual.from_string(s, pset)
                except Exception:
                    ind = tb.individual()
                pop.append(ind)
            while len(pop) < pop_size:
                pop.append(tb.individual())
        else:
            pop = tb.population(n=pop_size)

        # Valuto solo gli individui iniziali/migrati che non hanno ancora una fitness valida
        for ind in pop:
            if not ind.fitness.valid:
                ind.fitness.values = tb.evaluate(ind)

        # Ciclo generazionale locale dell'isola
        cxpb, mutpb = 0.7, 0.3
        for _ in range(n_gen):
            offspring = list(map(tb.clone, tb.select(pop, len(pop))))
            for a, b in zip(offspring[::2], offspring[1::2]):
                if random.random() < cxpb:
                    tb.mate(a, b)
                    del a.fitness.values, b.fitness.values
            for m in offspring:
                if random.random() < mutpb:
                    tb.mutate(m)
                    del m.fitness.values
            for ind in offspring:
                if not ind.fitness.valid:
                    ind.fitness.values = tb.evaluate(ind)

            # Elitismo locale: salvo i 3 migliori individui della generazione precedente
            pop = tools.selBest(pop, 3) + offspring[:-3]

        # Ordino tutta la popolazione per fitness decrescente prima di restituirla:
        # così apply_migration() nel Master può prendere i migliori in testa [:rate]
        # e rimpiazzare sempre i peggiori in coda [:-rate]
        pop = tools.selBest(pop, len(pop))

        # Estraggo fino a 15 candidati distinti dai top dell'isola da proporre al Master
        candidates = []
        seen_local = set()
        for ind in pop[:min(len(pop), 15)]:
            s, nested, rate, sig_norm = evaluator.sig_of(ind)
            if s in seen_local:
                continue
            # Filtro preliminare: scarto formule quasi banali o costanti prima ancora del harvesting
            if 0.05 <= rate <= 0.95 and np.any(sig_norm):
                candidates.append((s, len(ind), nested, sig_norm))
                seen_local.add(s)

        # Serializzo la popolazione ordinata come stringhe per il ritorno al Master
        final_pop_strings = [str(ind) for ind in pop]

        return island_id, final_pop_strings, candidates
    finally:
        # Rilascio esplicitamente ogni vista/puntatore al buffer prima di chiudere shm,
        # altrimenti Python solleva BufferError ("cannot close exported pointers exist")
        if evaluator is not None:
            evaluator.archive_view = None
        del tb, evaluator, archive_view, full_archive
        shm.close()


# -----------------------------------------------------------------------------
# 5. Topologia e Migrazione
# -----------------------------------------------------------------------------
def apply_migration(populations, epoch, intra_rate=2, inter_rate=1):
    """Applico la migrazione ad anello bipartito tra le popolazioni delle isole.

    1. Scambio Intra-Nicchia (ogni epoca):
       Le isole gemelle (0<->1, 2<->3, 4<->5, 6<->7) si scambiano i 2 top individui
       per accelerare il raffinamento nella stessa regione semantica.
    2. Scambio Inter-Nicchia (ogni 2 epoche):
       Ponte ad anello 1 -> 2, 3 -> 4, 5 -> 6, 7 -> 0 con 1 solo migrante, così le
       isole restano abbastanza isolate da mantenere la specializzazione ma possono
       combinare mattoni di nicchie diverse (es. Safety + Liveness).
    """
    n_islands = len(populations)

    # 1. Intra-nicchia (isole gemelle a coppie)
    for i in range(0, n_islands, 2):
        j = i + 1
        if j < n_islands and populations[i] and populations[j]:
            # Sfrutto il fatto che populations[k] è già ordinata per fitness decrescente
            migrants_i = populations[i][:intra_rate]
            migrants_j = populations[j][:intra_rate]

            # Rimpiazzo i peggiori in coda alla popolazione ricevente
            populations[i] = populations[i][:-intra_rate] + migrants_j
            populations[j] = populations[j][:-intra_rate] + migrants_i

    # 2. Inter-nicchia (anello globale ogni 2 epoche)
    if epoch % 2 == 0:
        bridges = [(1, 2), (3, 4), (5, 6), (7, 0)]
        for src, dst in bridges:
            if src < n_islands and dst < n_islands and populations[src] and populations[dst]:
                migrant = populations[src][:inter_rate]
                populations[dst] = populations[dst][:-inter_rate] + migrant

    return populations


def get_executor(n_workers):
    """Creo un ProcessPoolExecutor per vero parallelismo multi-core su HPC.

    Se l'ambiente locale (es. container o sandbox ristretti) blocca i semafori POSIX,
    ripiego automaticamente su ThreadPoolExecutor per non bloccare il debug locale.
    """
    try:
        ex = concurrent.futures.ProcessPoolExecutor(max_workers=n_workers)
        return ex, "process (multi-core reale)"
    except Exception:
        return concurrent.futures.ThreadPoolExecutor(max_workers=n_workers), "thread (fallback locale)"


# -----------------------------------------------------------------------------
# 6. Main: Coordinatore Master (Algoritmo Principale)
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-formulas", type=int, default=5000,
                        help="Numero target di formule ortogonali da generare (default: 5000)")
    parser.add_argument("--n-islands", type=int, default=8,
                        help="Numero di isole parallele / processi CPU (default: 8)")
    parser.add_argument("--pop-per-island", type=int, default=60,
                        help="Dimensione della popolazione per ciascuna isola (default: 60)")
    parser.add_argument("--gen-per-epoch", type=int, default=10,
                        help="Generazioni DEAP per isola prima di migrazione e raccolta (default: 10)")
    parser.add_argument("--max-epochs", type=int, default=2000,
                        help="Numero massimo di epoche globali prima dell'arresto (default: 2000)")
    parser.add_argument("--resume", action="store_true",
                        help="Riprende dall'archivio formulas.json esistente nella cartella output senza ricominciare da zero")
    parser.add_argument("--max-stall-epochs", type=int, default=20,
                        help="Epoche consecutive senza nuove formule prima dello stop per saturazione (default: 20)")
    parser.add_argument("--sim-thr", type=float, default=0.6,
                        help="Soglia massima di similarità per entrare nell'archivio (default: 0.6)")
    parser.add_argument("--pool-size", type=int, default=1024,
                        help="Numero di tracce nel pool A di evoluzione (default: 1024)")
    parser.add_argument("--val-pool-size", type=int, default=2048,
                        help="Numero di tracce nel pool B hold-out di validazione nel Master (default: 2048)")
    parser.add_argument("--min-len", type=int, default=MIN_LEN,
                        help="Lunghezza minima delle tracce (default: 3)")
    parser.add_argument("--max-len", type=int, default=MAX_LEN,
                        help="Lunghezza massima delle tracce / orizzonte temporale (default: 20 o 100)")
    parser.add_argument("--max-height", type=int, default=7,
                        help="Altezza massima degli alberi LTLf (default: 7)")
    parser.add_argument("--traces-per-formula", type=int, default=4,
                        help="Tracce campionate per formula nel dataset finale (default: 4)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Seed iniziale per la riproducibilità (default: 42)")
    parser.add_argument("--output-dir", type=str, default="data/data_gp_island",
                        help="Cartella di destinazione dei dataset e delle formule (default: data/data_gp_island)")
    args = parser.parse_args()

    # Uso due pool indipendenti:
    # - Pool A (condiviso con le isole) guida la selezione evolutiva
    # - Pool B (hold-out visto solo dal Master) evita overfitting semantico su Pool A
    rng = np.random.default_rng(args.seed)
    rng_val = np.random.default_rng(args.seed + 99999)

    print("=" * 75)
    print("🚀 AVVIO GP AD ISOLE: Generazione Formule LTLf Ortogonali")
    print(f"  • Isole parallele (CPU Core): {args.n_islands}")
    print(f"  • Popolazione totale:         {args.n_islands * args.pop_per_island} ({args.pop_per_island} per isola)")
    print(f"  • Pool A (Evoluzione):        {args.pool_size} tracce (SharedMemory float32)")
    print(f"  • Pool B (Hold-Out Master):   {args.val_pool_size} tracce")
    print(f"  • Orizzonte temporale tracce: min_len={args.min_len}, max_len={args.max_len}")
    print(f"  • Soglia similarità phi:      <= {args.sim_thr}")
    print(f"  • Obiettivo formule:          {args.n_formulas}")
    executor, exec_mode = get_executor(args.n_islands)
    print(f"  • Modalità esecutore:         {exec_mode}")
    print("=" * 75)

    vals, valid = make_trace_pool(args.pool_size, rng, min_len=args.min_len, max_len=args.max_len)
    vals_val, valid_val = make_trace_pool(args.val_pool_size, rng_val, min_len=args.min_len, max_len=args.max_len)

    # Pre-alloco entrambi gli archivi alla dimensione finale (n_formulas) invece di usare
    # np.vstack incrementale, evitando riallocazioni O(K^2) e fissando l'indirizzo della SharedMemory
    archive_shape = (args.n_formulas, args.pool_size)
    nbytes_a = args.n_formulas * args.pool_size * np.dtype(np.float32).itemsize
    archive_b = np.zeros((args.n_formulas, args.val_pool_size), dtype=np.float32)

    accepted_formulas = []  # Lista di tuple: (stringa_formula, dimensione_albero)
    seen_formulas = set()
    populations = [[] for _ in range(args.n_islands)]
    n_accepted = 0

    t0 = time.perf_counter()
    stall_epochs = 0
    resolved_output = args.output_dir if os.path.isabs(args.output_dir) else os.path.join(BASE_DIR, args.output_dir)
    os.makedirs(resolved_output, exist_ok=True)
    checkpoint_file = os.path.join(resolved_output, "formulas.json")

    shm = None
    archive_a = None
    try:
        # Creo il blocco SharedMemory per Pool A così tutti i worker lo leggono a zero copie
        shm = shared_memory.SharedMemory(create=True, size=nbytes_a)
        archive_a = np.ndarray(archive_shape, dtype=np.float32, buffer=shm.buf)
        archive_a.fill(0.0)

        # Se riprendo un job HPC interrotto (--resume), ricarico formulas.json e ricostruisco
        # le firme su entrambi i pool A e B prima di ripartire con le epoche
        if args.resume and os.path.exists(checkpoint_file):
            print(f"📥 Ripresa attiva: caricamento archivio precedente da {checkpoint_file}...", flush=True)
            try:
                with open(checkpoint_file) as fp:
                    saved = json.load(fp)
                from compare_datasets import spot_to_nested
                for f, size in saved:
                    if n_accepted >= args.n_formulas:
                        break
                    if f not in seen_formulas:
                        nested = spot_to_nested(f)
                        sig_a = signature(nested, vals, valid)
                        sig_b = signature(nested, vals_val, valid_val)
                        archive_a[n_accepted] = normalize_signature(sig_a)
                        archive_b[n_accepted] = normalize_signature(sig_b)
                        n_accepted += 1
                        seen_formulas.add(f)
                        accepted_formulas.append((f, size))
                print(f"✅ Caricate con successo {n_accepted} formule nell'archivio globale (Pool A & B)!", flush=True)
            except Exception as e:
                print(f"⚠️ Errore nel caricamento del checkpoint: {e}. Si riparte da zero.", flush=True)
                n_accepted = 0
                accepted_formulas.clear()
                seen_formulas.clear()
                archive_a.fill(0.0)
                archive_b.fill(0.0)

        with executor:
            for epoch in range(1, args.max_epochs + 1):
                if n_accepted >= args.n_formulas:
                    print(f"\n🎯 Obiettivo già raggiunto dal checkpoint: {n_accepted} formule!", flush=True)
                    break

                t_epoch_start = time.perf_counter()

                # Lancio tutte le isole in parallelo passando solo nome shm e contatore corrente
                futures = []
                for island_id in range(args.n_islands):
                    f = executor.submit(
                        run_island_epoch,
                        island_id=island_id,
                        serialized_pop=populations[island_id],
                        shm_name=shm.name,
                        archive_shape=archive_shape,
                        archive_count=n_accepted,
                        vals=vals,
                        valid=valid,
                        n_gen=args.gen_per_epoch,
                        pop_size=args.pop_per_island,
                        max_height=args.max_height,
                        seed=args.seed + (epoch * 100) + island_id,
                    )
                    futures.append(f)

                # Raccogliamo le popolazioni aggiornate e i candidati mano a mano che terminano
                epoch_candidates = []
                for f in concurrent.futures.as_completed(futures):
                    island_id, new_pop, candidates = f.result()
                    populations[island_id] = new_pop
                    epoch_candidates.extend(candidates)

                # -----------------------------------------------------------------
                # Fase di Raccolta (Harvesting) con Doppio Filtro (Pool A + Pool B)
                # -----------------------------------------------------------------
                newly_added = 0
                rej_a = 0
                rej_b = 0
                # Ordino i candidati per dimensione crescente: a parità di epoca preferisco
                # inserire in archivio formule sintatticamente più compatte
                epoch_candidates.sort(key=lambda x: x[1])

                for s, size, nested, sig_norm_a in epoch_candidates:
                    if n_accepted >= args.n_formulas:
                        break
                    if s in seen_formulas:
                        continue
                    if not np.any(sig_norm_a):
                        continue

                    # 1. Verifico l'ortogonalità su Pool A rispetto all'archivio già aggiornato
                    #    (due candidati simili nella stessa epoca non possono entrare entrambi)
                    if fast_similarity(sig_norm_a, archive_a, n_accepted) > args.sim_thr:
                        rej_a += 1
                        continue

                    # 2. Verifico l'ortogonalità anche su Pool B (Hold-Out) per confermare che
                    #    la bassa correlazione non sia un artefatto delle tracce di evoluzione
                    sig_b = signature(nested, vals_val, valid_val)
                    sig_norm_b = normalize_signature(sig_b)
                    if not np.any(sig_norm_b) or fast_similarity(sig_norm_b, archive_b, n_accepted) > args.sim_thr:
                        rej_b += 1
                        continue

                    # 3. Inserimento diretto negli slot pre-allocati (zero riallocazioni)
                    archive_a[n_accepted] = sig_norm_a
                    archive_b[n_accepted] = sig_norm_b
                    n_accepted += 1
                    seen_formulas.add(s)
                    accepted_formulas.append((s, size))
                    newly_added += 1
                    if n_accepted >= args.n_formulas:
                        break

                # -----------------------------------------------------------------
                # Fase di Migrazione (Topologia Bipartita)
                # -----------------------------------------------------------------
                populations = apply_migration(populations, epoch)

                # Aggiorno il contatore di stallo per capire quando lo spazio si satura
                if newly_added > 0:
                    stall_epochs = 0
                else:
                    stall_epochs += 1

                elapsed = time.perf_counter() - t0
                t_epoch = time.perf_counter() - t_epoch_start
                print(f"[Epoca {epoch:3d}/{args.max_epochs}] "
                      f"Formule: {n_accepted:5d}/{args.n_formulas} "
                      f"(+{newly_added:2d} | Rej A:{rej_a:3d} B:{rej_b:2d}) | "
                      f"Stall: {stall_epochs:2d}/{args.max_stall_epochs} | "
                      f"Tempo epoca: {t_epoch:.1f}s | Tot: {elapsed:.0f}s",
                      flush=True)

                # Salvo su disco ogni 10 epoche così un eventuale timeout Slurm non perde il lavoro
                if epoch % 10 == 0 or n_accepted >= args.n_formulas:
                    with open(checkpoint_file, "w") as fp:
                        json.dump(accepted_formulas, fp, indent=2)

                # Condizioni di arresto: target raggiunto oppure spazio semantico saturo
                if n_accepted >= args.n_formulas:
                    print(f"\n🎯 Obiettivo raggiunto: {n_accepted} formule ortogonali trovate!")
                    break
                if stall_epochs >= args.max_stall_epochs:
                    print(f"\n⚠️ Arresto per saturazione spazio: nessuna formula ortogonale trovata per {stall_epochs} epoche consecutive.")
                    break
    finally:
        # Garantisco chiusura e unlink della SharedMemory anche in caso di eccezione o Ctrl-C,
        # evitando di lasciare segmenti orfani in /dev/shm sui nodi del cluster
        del archive_a
        if shm is not None:
            try:
                shm.close()
            except Exception:
                pass
            try:
                shm.unlink()
            except FileNotFoundError:
                pass

    # Libero la RAM di archive_b prima di allocare i batch del campionamento finale
    del archive_b

    # -------------------------------------------------------------------------
    # 7. Generazione Dataset Finale (train/val/test/ood)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 75)
    print(f"Salvataggio finale in: {resolved_output}")
    with open(os.path.join(resolved_output, "formulas.json"), "w") as fp:
        json.dump(accepted_formulas, fp, indent=2)

    print(f"Campionamento tracce positive e negative ({args.traces_per_formula} tracce per formula)...")
    build_dataset(
        formulas=accepted_formulas,
        output_dir=resolved_output,
        traces_per_formula=args.traces_per_formula,
        seed=args.seed,
        min_len=args.min_len,
        max_len=args.max_len,
        use_fast_sampler=True,
    )
    print(f"🎉 Processo completato con successo in {time.perf_counter() - t0:.1f}s!")
    print("=" * 75)


if __name__ == "__main__":
    main()
