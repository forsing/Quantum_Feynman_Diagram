# Quantum_Feynman_Diagram 



# ============================================================
# Quantum_Feynman_Diagram_V1.py
#
# Quantum Feynman Diagram V1
# Perturbative Expansion
# Coherent Diagram Summation
# Quantum Interference
# Exact Seven-Particle Distribution
#
# LOTO 7/39
#
# Python 3.11.13
# Qiskit 1.4.4
# Apple M1 Pro - 16 GB RAM
#
# Lokalna kvantna simulacija.
#
# Svaki CSV se obradjuje zasebno.
# Redosled: od najstarijeg do najnovijeg kola.
#
# Fizicka inspiracija:
#
# - perturbativni razvoj
# - propagatori
# - direktne interakcije
# - virtuelna medjustanja
# - koherentno sabiranje amplituda
# - konstruktivna i destruktivna interferencija
#
# Prediktivna konstrukcija je matematicka adaptacija.
# ============================================================


import random
import csv
import math

from pathlib import Path
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.quantum_info import Operator


random.seed(39)
np.random.seed(39)


# ============================================================
# 1. KONFIGURACIJA
# ============================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_2990.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_plus_1746.csv"),
)



N = 39
K = 7

ORDERS = 4

MAX_RUN = 4

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

DETAILS = False

EPS = 1.0e-12
TOL = 1.0e-9

TOTAL_COMBINATIONS = math.comb(N, K)

# Jacina perturbativnog sprezanja.

COUPLING_GRID = (
    0.25,
    0.50,
    0.85,
    1.20,
    1.60,
)

# Relativna faza susednih redova dijagrama.

PHASE_GRID = (
    0.0,
    math.pi / 6.0,
    math.pi / 3.0,
    math.pi / 2.0,
    2.0 * math.pi / 3.0,
)

# Jacina istorijskog signala u amplitudama.

SIGNAL_GRID = (
    0.08,
    0.20,
    0.40,
)

# Memorijski ogranicena egzaktna pretraga.

PREFIX_BATCH = 512

QUANTUM_BATCH = 8192


# ============================================================
# 2. STRUKTURE PODATAKA
# ============================================================

@dataclass(frozen=True)
class Parameters:

    coupling: float
    phase: float
    signal: float


@dataclass
class InteractionModel:

    base_amplitude: np.ndarray
    input_mean: np.ndarray
    input_scale: np.ndarray
    propagator_1: np.ndarray
    propagator_2: np.ndarray
    propagator_3: np.ndarray


@dataclass
class Result:

    filename: str
    parameters: Parameters
    validation_nll: float
    test_nll: float
    prediction: tuple
    log_probability: float
    diagram_amplitudes: np.ndarray
    next_factors: np.ndarray


# ============================================================
# 3. UCITAVANJE CSV-a
# ============================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV nije pronadjen: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as handle:

        sample = handle.read(8192)
        handle.seek(0)

        try:

            dialect = csv.Sniffer().sniff(
                sample,
                delimiters=",;\t|"
            )

            reader = csv.reader(
                handle,
                dialect
            )

        except csv.Error:

            reader = csv.reader(
                handle,
                delimiter=","
            )

        for line_number, row in enumerate(
            reader,
            start=1
        ):

            if not row:
                continue

            if all(not item.strip() for item in row):
                continue

            if len(row) == 1:
                row = row[0].strip().split()

            if len(row) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    f"ocekivano 7 brojeva, dobijeno {len(row)}."
                )

            values = []

            try:

                for item in row:

                    value = float(item.strip())

                    if not math.isfinite(value):
                        raise ValueError

                    if not value.is_integer():
                        raise ValueError

                    values.append(int(value))

            except ValueError as exc:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravna numericka vrednost."
                ) from exc

            if len(set(values)) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "ponovljen broj."
                )

            if min(values) < 1 or max(values) > N:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "broj izvan opsega 1-39."
                )

            rows.append(sorted(values))

    if len(rows) < 100:

        raise ValueError(
            f"{path.name}: premalo istorijskih kola."
        )

    return np.asarray(
        rows,
        dtype=np.int16
    )


def encode_draws(draws):

    states = np.zeros(
        (len(draws), N),
        dtype=np.float64
    )

    states[
        np.arange(len(draws))[:, None],
        draws - 1
    ] = 1.0

    if not np.all(
        states.sum(axis=1) == K
    ):

        raise ArithmeticError(
            "Neispravno kodiranje kombinacija."
        )

    return states


# ============================================================
# 4. HRONOLOSKA PODELA
# ============================================================

def chronological_split(length):

    train_end = int(
        length * TRAIN_RATIO
    )

    validation_end = int(
        length *
        (TRAIN_RATIO + VALIDATION_RATIO)
    )

    if not (
        3 < train_end
        < validation_end
        < length
    ):

        raise ValueError(
            "Neispravna hronoloska podela."
        )

    return train_end, validation_end


# ============================================================
# 5. UCENJE INTERAKCIJA
#
# P = vremenski propagator.
#
# P_ij opisuje standardizovanu povezanost:
#
# prisustvo broja i u prethodnom kolu
# sa prisustvom broja j u sledecem kolu.
#
# P^2 opisuje putanje preko jednog posrednog cvora.
#
# P^3 opisuje putanje preko dva posredna cvora.
#
# Propagator nije izlazni regresioni sloj.
# ============================================================

def fit_interaction_model(history):

    if len(history) < 4:

        raise ValueError(
            "Premalo istorijskih prelaza."
        )

    previous = history[:-1]
    following = history[1:]

    count = len(previous)

    input_mean = previous.mean(axis=0)
    output_mean = following.mean(axis=0)

    centered_input = (
        previous - input_mean
    )

    centered_output = (
        following - output_mean
    )

    input_scale = np.sqrt(
        np.mean(
            centered_input ** 2,
            axis=0
        )
    )

    output_scale = np.sqrt(
        np.mean(
            centered_output ** 2,
            axis=0
        )
    )

    input_scale = np.where(
        input_scale > EPS,
        input_scale,
        1.0
    )

    output_scale = np.where(
        output_scale > EPS,
        output_scale,
        1.0
    )

    standardized_input = (
        centered_input / input_scale
    )

    standardized_output = (
        centered_output / output_scale
    )

    # Direktne vremenske interakcije.

    propagator = (
        standardized_input.T
        @
        standardized_output
    ) / count

    # Normalizacija operatorskom normom.
    # Stabilizuje vise redove propagacije.

    singular_values = np.linalg.svd(
        propagator,
        compute_uv=False
    )

    spectral_norm = float(
        singular_values[0]
    )

    if spectral_norm > EPS:

        propagator = (
            propagator / spectral_norm
        )

    else:

        propagator = np.zeros_like(
            propagator
        )

    # Prvi red.

    propagator_1 = propagator

    # Drugi red:
    #
    # P2_ij = suma_k P_ik P_kj

    propagator_2 = (
        propagator_1
        @
        propagator_1
    )

    # Treci red:
    #
    # P3_ij = suma_kl P_ik P_kl P_lj

    propagator_3 = (
        propagator_2
        @
        propagator_1
    )

    # Osnovna empirijska raspodela.
    #
    # Koristi se odnos verovatnoca prisustva
    # i odsustva broja.
    #
    # Za fiksnu kardinalnost 7 ovo daje
    # uslovnu Bernulijevu osnovu amplituda.

    base_probability = np.clip(
        output_mean,
        EPS,
        1.0 - EPS
    )

    base_amplitude = np.sqrt(
        base_probability
        /
        (1.0 - base_probability)
    )

    if not np.all(np.isfinite(base_amplitude)):

        raise ArithmeticError(
            "Neispravne osnovne amplitude."
        )

    for matrix in (
        propagator_1,
        propagator_2,
        propagator_3
    ):

        if not np.all(np.isfinite(matrix)):

            raise ArithmeticError(
                "Neispravan propagator."
            )

    return InteractionModel(
        base_amplitude=base_amplitude,
        input_mean=input_mean,
        input_scale=input_scale,
        propagator_1=propagator_1,
        propagator_2=propagator_2,
        propagator_3=propagator_3
    )


# ============================================================
# 6. KONSTRUKCIJA DIJAGRAMA
#
# Za predikciju kola t koriste se:
#
# red 0 : naucena osnovna raspodela
#
# red 1 : x_(t-1) P
#
# red 2 : x_(t-2) P^2
#
# red 3 : x_(t-3) P^3
#
# Svaki red koristi odgovarajuci istorijski izvor.
#
# Nema koriscenja buduceg kola.
# ============================================================

def interaction_signals(
    model,
    states,
    target_indices
):

    target_indices = np.asarray(
        target_indices,
        dtype=np.int64
    )

    if target_indices.ndim != 1:

        raise ValueError(
            "Indeksi moraju biti jednodimenzionalni."
        )

    if (
        np.any(target_indices < 3)
        or np.any(target_indices > len(states))
    ):

        raise ValueError(
            "Neispravni vremenski indeksi."
        )

    batch = len(target_indices)

    signals = np.zeros(
        (batch, ORDERS, N),
        dtype=np.float64
    )

    propagators = (
        model.propagator_1,
        model.propagator_2,
        model.propagator_3,
    )

    for order, propagator in enumerate(
        propagators,
        start=1
    ):

        historical_input = states[
            target_indices - order
        ]

        standardized = (
            historical_input
            -
            model.input_mean
        ) / model.input_scale

        propagated = (
            standardized
            @
            propagator
        )

        # Ogranicena nelinearna transformacija
        # cuva znak propagiranog uticaja.

        signals[:, order, :] = np.tanh(
            propagated
        )

    if not np.all(np.isfinite(signals)):

        raise ArithmeticError(
            "Neispravni signali dijagrama."
        )

    return signals


# ============================================================
# 7. ELEMENTARNI SIMETRICNI POLINOM
#
# e_k(x_1,...,x_n) =
#
# suma proizvoda svih podskupova velicine k.
#
# Koristi se za egzaktnu normalizaciju
# amplituda kompletnih kombinacija.
#
# Ne zahteva generisanje svih sedmorki.
# ============================================================

def elementary_symmetric(
    values,
    degree=K
):

    values = np.asarray(
        values,
        dtype=np.float64
    )

    if values.ndim < 1:

        raise ValueError(
            "Neispravan ulaz polinoma."
        )

    width = values.shape[-1]

    if degree < 0 or degree > width:

        raise ValueError(
            "Neispravan stepen polinoma."
        )

    coefficients = np.zeros(
        values.shape[:-1] + (degree + 1,),
        dtype=np.float64
    )

    coefficients[..., 0] = 1.0

    for index in range(width):

        upper = min(
            degree,
            index + 1
        )

        for d in range(
            upper,
            0,
            -1
        ):

            coefficients[..., d] += (
                values[..., index]
                *
                coefficients[..., d - 1]
            )

    return coefficients[..., degree]


# ============================================================
# 8. NORMALIZOVANE AMPLITUDE DIJAGRAMA
#
# Za red r i sedmorku S:
#
# A_r(S) = proizvod f_r(j), j pripada S
#
# Faktori se normalizuju tako da:
#
# suma_S |A_r(S)|^2 = 1
#
# Normalizacija ima zatvoren oblik preko e_7.
# ============================================================

def diagram_factors(
    model,
    signals,
    strength
):

    factors = (
        model.base_amplitude[None, None, :]
        *
        np.exp(
            strength * signals
        )
    )

    squared_norm = elementary_symmetric(
        factors ** 2,
        K
    )

    if np.any(squared_norm <= 0.0):

        raise ArithmeticError(
            "Nulta norma dijagrama."
        )

    if not np.all(np.isfinite(squared_norm)):

        raise ArithmeticError(
            "Neispravna norma dijagrama."
        )

    # Svaka sedmorka sadrzi K pojedinacnih faktora.

    scale = squared_norm ** (
        1.0 / (2.0 * K)
    )

    factors = (
        factors / scale[:, :, None]
    )

    if np.any(factors <= 0.0):

        raise ArithmeticError(
            "Nepozitivan faktor amplitude."
        )

    return factors


# ============================================================
# 9. GRAMOVA MATRICA DIJAGRAMA
#
# G_rs = suma_S A_r(S) A_s(S)
#
# Za produktne amplitude:
#
# G_rs = e_7(f_r * f_s)
#
# Ova matrica omogucava egzaktnu normalizaciju
# interferentne raspodele svih sedmorki.
# ============================================================

def diagram_gram(
    factors,
    degree=K
):

    batch, orders, width = factors.shape

    gram = np.empty(
        (batch, orders, orders),
        dtype=np.float64
    )

    for first in range(orders):

        for second in range(
            first,
            orders
        ):

            product = (
                factors[:, first, :]
                *
                factors[:, second, :]
            )

            value = elementary_symmetric(
                product,
                degree
            )

            gram[:, first, second] = value
            gram[:, second, first] = value

    if not np.all(np.isfinite(gram)):

        raise ArithmeticError(
            "Neispravna Gramova matrica."
        )

    return gram


# ============================================================
# 10. PERTURBATIVNI KOEFICIJENTI
#
# c_r = g^r / r!
#
# r = 0, 1, 2, 3
#
# Relativne faze se uvode u Qiskit kolu.
# ============================================================

def perturbative_coefficients(coupling):

    if coupling < 0.0:

        raise ValueError(
            "Sprezanje ne sme biti negativno."
        )

    return np.asarray(
        [
            coupling ** order
            /
            math.factorial(order)
            for order in range(ORDERS)
        ],
        dtype=np.float64
    )


# ============================================================
# 11. QISKIT FEYNMAN INTERFEROMETAR
#
# Dva qubita predstavljaju red dijagrama:
#
# |00> = red 0
# |01> = red 1
# |10> = red 2
# |11> = red 3
#
# Fazne rotacije:
#
# P(phi)  na qubitu 0
# P(2phi) na qubitu 1
#
# Svaki red dobija fazu exp(i*r*phi).
#
# Hadamardove transformacije sabiraju amplitude.
#
# Amplituda izlaza |00>:
#
# 1/2 * suma_r c_r A_r(S) exp(i*r*phi)
#
# Bornovo pravilo daje interferentnu verovatnocu.
# ============================================================

def build_quantum_interferometer(phase):

    circuit = QuantumCircuit(2)

    circuit.p(
        float(phase),
        0
    )

    circuit.p(
        float(2.0 * phase),
        1
    )

    circuit.h(0)
    circuit.h(1)

    operator = Operator(
        circuit
    )

    matrix = np.asarray(
        operator.data,
        dtype=np.complex128
    )

    if not np.allclose(
        matrix.conj().T @ matrix,
        np.eye(ORDERS),
        atol=TOL,
        rtol=0.0
    ):

        raise ArithmeticError(
            "Kvantni interferometar nije unitaran."
        )

    return operator


# ============================================================
# 12. QISKIT KOHERENTNO SABIRANJE DIJAGRAMA
#
# Svaki red ulaza predstavlja drugu sedmorku.
#
# Dodatni qubiti predstavljaju indeks kandidata.
# Qubiti 0 i 1 predstavljaju red dijagrama.
#
# Interferometar deluje na qubite dijagrama.
#
# Kandidati se medjusobno ne mesaju.
#
# Nema simulacije merenja sa slucajnim shots.
# Koriste se egzaktne kompleksne amplitude.
# ============================================================

def quantum_coherent_amplitudes(
    diagram_values,
    coefficients,
    operator
):

    diagram_values = np.asarray(
        diagram_values,
        dtype=np.float64
    )

    if (
        diagram_values.ndim != 2
        or diagram_values.shape[1] != ORDERS
    ):

        raise ValueError(
            "Ocekivane su cetiri amplitude po kandidatu."
        )

    count = len(diagram_values)

    output = np.empty(
        count,
        dtype=np.complex128
    )

    for start in range(
        0,
        count,
        QUANTUM_BATCH
    ):

        end = min(
            start + QUANTUM_BATCH,
            count
        )

        chunk = diagram_values[
            start:end
        ]

        size = len(chunk)

        padded_size = (
            1 << (size - 1).bit_length()
        )

        amplitudes = np.zeros(
            (padded_size, ORDERS),
            dtype=np.complex128
        )

        amplitudes[:size] = (
            chunk * coefficients[None, :]
        )

        norm = float(
            np.linalg.norm(
                amplitudes.ravel()
            )
        )

        if not math.isfinite(norm):

            raise ArithmeticError(
                "Neispravna ulazna norma dijagrama."
            )

        if norm <= 0.0:

            output[start:end] = 0.0
            continue

        state = Statevector(
            amplitudes.ravel() / norm
        )

        evolved = state.evolve(
            operator,
            qargs=[0, 1]
        )

        evolved_amplitudes = np.asarray(
            evolved.data,
            dtype=np.complex128
        ).reshape(
            padded_size,
            ORDERS
        )

        # Izlaz |00> predstavlja koherentni zbir.
        #
        # Faktor 2 uklanja zajednicki faktor
        # dve Hadamardove transformacije.
        #
        # Faktor norm vraca izvornu razmeru.

        output[start:end] = (
            2.0
            *
            norm
            *
            evolved_amplitudes[:size, 0]
        )

    if not np.all(np.isfinite(output)):

        raise ArithmeticError(
            "Neispravan izlaz kvantnog interferometra."
        )

    return output


# ============================================================
# 13. QISKIT KOMPLEKSNI KOEFICIJENTI
#
# Isti Qiskit operator koji sabira amplitude
# odredjuje kompleksne koeficijente za normalizaciju.
# ============================================================

def quantum_complex_coefficients(
    coefficients,
    operator
):

    first_row = np.asarray(
        operator.data[0, :],
        dtype=np.complex128
    )

    return (
        2.0
        *
        first_row
        *
        coefficients
    )


# ============================================================
# 14. EGZAKTNA NORMALIZACIJA RASPODELE
#
# A(S) = suma_r b_r A_r(S)
#
# P(S) = |A(S)|^2 / Z
#
# Z = b* G b
#
# G je Gramova matrica svih dijagrama.
# ============================================================

def partition_function(
    gram,
    complex_coefficients
):

    total = np.einsum(
        "i,bij,j->b",
        complex_coefficients.conj(),
        gram,
        complex_coefficients,
        optimize=False
    )

    if np.max(np.abs(total.imag)) > 1.0e-8:

        raise ArithmeticError(
            "Particiona funkcija ima imaginarni deo."
        )

    partition = total.real

    if np.any(partition <= 0.0):

        raise ArithmeticError(
            "Particiona funkcija nije pozitivna."
        )

    if not np.all(np.isfinite(partition)):

        raise ArithmeticError(
            "Neispravna particiona funkcija."
        )

    return partition


# ============================================================
# 15. AMPLITUDE POZNATIH STVARNIH KOMBINACIJA
# ============================================================

def observed_diagram_values(
    factors,
    actual_indices
):

    actual_indices = np.asarray(
        actual_indices,
        dtype=np.int64
    )

    if actual_indices.shape != (
        len(factors),
        K
    ):

        raise ValueError(
            "Neispravan oblik stvarnih kombinacija."
        )

    selected = np.take_along_axis(
        factors,
        actual_indices[:, None, :],
        axis=2
    )

    values = np.prod(
        selected,
        axis=2
    )

    return values


# ============================================================
# 16. NEGATIVNA LOG-VEROVATNOCA
#
# NLL se racuna nad kompletnom stvarnom sedmorkom.
# ============================================================

def distribution_nll(
    diagram_values,
    gram,
    coefficients,
    operator
):

    amplitudes = quantum_coherent_amplitudes(
        diagram_values,
        coefficients,
        operator
    )

    complex_coefficients = (
        quantum_complex_coefficients(
            coefficients,
            operator
        )
    )

    partition = partition_function(
        gram,
        complex_coefficients
    )

    probabilities = (
        np.abs(amplitudes) ** 2
        /
        partition
    )

    if not np.all(np.isfinite(probabilities)):

        raise ArithmeticError(
            "Neispravne prediktivne verovatnoce."
        )

    if np.any(probabilities > 1.0 + TOL):

        raise ArithmeticError(
            "Verovatnoca kombinacije je veca od 1."
        )

    if np.any(probabilities <= 0.0):
        return math.inf

    return float(
        -np.mean(
            np.log(probabilities)
        )
    )


# ============================================================
# 17. HRONOLOSKA VALIDACIJA
#
# Propagatori se uce samo na treningu.
#
# Validacija bira:
#
# - jacinu sprezanja
# - relativnu fazu dijagrama
# - intenzitet istorijskog signala
#
# Test ne ucestvuje u izboru.
# ============================================================

def select_parameters(
    states,
    draws,
    train_end,
    validation_end
):

    model = fit_interaction_model(
        states[:train_end]
    )

    target_indices = np.arange(
        train_end,
        validation_end,
        dtype=np.int64
    )

    signals = interaction_signals(
        model,
        states,
        target_indices
    )

    actual_indices = (
        draws[
            train_end:
            validation_end
        ].astype(np.int64)
        -
        1
    )

    operators = {
        phase: build_quantum_interferometer(
            phase
        )
        for phase in PHASE_GRID
    }

    best_loss = math.inf
    best_parameters = None

    for strength in SIGNAL_GRID:

        factors = diagram_factors(
            model,
            signals,
            strength
        )

        gram = diagram_gram(
            factors
        )

        observed = observed_diagram_values(
            factors,
            actual_indices
        )

        for coupling in COUPLING_GRID:

            coefficients = (
                perturbative_coefficients(
                    coupling
                )
            )

            for phase in PHASE_GRID:

                operator = operators[phase]

                loss = distribution_nll(
                    observed,
                    gram,
                    coefficients,
                    operator
                )

                if DETAILS:

                    print(
                        f"Signal {strength:.3f} | "
                        f"g {coupling:.3f} | "
                        f"Faza {phase:.5f} | "
                        f"NLL {loss:.8f}"
                    )

                if loss < best_loss:

                    best_loss = loss

                    best_parameters = Parameters(
                        coupling=float(coupling),
                        phase=float(phase),
                        signal=float(strength)
                    )

    if best_parameters is None:

        raise ArithmeticError(
            "Validacija nije pronasla konacnu raspodelu."
        )

    return best_parameters, best_loss


# ============================================================
# 18. NEZAVISNI HRONOLOSKI TEST
#
# Nakon validacije propagatori se ponovo uce
# na treningu i validaciji.
#
# Test koristi vec izabrane parametre.
# ============================================================

def evaluate_test(
    states,
    draws,
    validation_end,
    parameters
):

    model = fit_interaction_model(
        states[:validation_end]
    )

    target_indices = np.arange(
        validation_end,
        len(states),
        dtype=np.int64
    )

    signals = interaction_signals(
        model,
        states,
        target_indices
    )

    factors = diagram_factors(
        model,
        signals,
        parameters.signal
    )

    gram = diagram_gram(
        factors
    )

    actual_indices = (
        draws[validation_end:].astype(
            np.int64
        )
        -
        1
    )

    observed = observed_diagram_values(
        factors,
        actual_indices
    )

    coefficients = perturbative_coefficients(
        parameters.coupling
    )

    operator = build_quantum_interferometer(
        parameters.phase
    )

    return distribution_nll(
        observed,
        gram,
        coefficients,
        operator
    )


# ============================================================
# 19. ELEMENTI EGZAKTNOG DEKODERA
#
# Svaka sedmorka se predstavlja kao rastuci niz:
#
# a < b < c < d < e < f < g
#
# Dekoder koristi proizvode amplituda cetiri dijagrama.
#
# Za svaki prefiks racuna se gornja granica amplitude
# svih mogucih njegovih nastavaka.
#
# Grane koje ne mogu dostici trenutni maksimum
# izostavljaju se iz dalje pretrage.
# ============================================================

def suffix_product_bounds(
    factors,
    degree=K
):

    orders, width = factors.shape

    bounds = np.zeros(
        (width + 1, degree + 1, orders),
        dtype=np.float64
    )

    bounds[:, 0, :] = 1.0

    for position in range(
        width - 1,
        -1,
        -1
    ):

        for count in range(
            1,
            degree + 1
        ):

            skip = bounds[
                position + 1,
                count
            ]

            take = (
                factors[:, position]
                *
                bounds[
                    position + 1,
                    count - 1
                ]
            )

            bounds[
                position,
                count
            ] = np.maximum(
                skip,
                take
            )

    return bounds


def longest_run(numbers):

    numbers = tuple(
        sorted(int(value) for value in numbers)
    )

    if not numbers:
        return 0

    longest = 1
    current = 1

    for first, second in zip(
        numbers,
        numbers[1:]
    ):

        if second == first + 1:

            current += 1

        else:

            current = 1

        longest = max(
            longest,
            current
        )

    return longest


def validate_prediction(numbers):

    if len(numbers) != K:

        raise ArithmeticError(
            "NEXT nema sedam brojeva."
        )

    if len(set(numbers)) != K:

        raise ArithmeticError(
            "NEXT sadrzi ponovljene brojeve."
        )

    if min(numbers) < 1 or max(numbers) > N:

        raise ArithmeticError(
            "NEXT je izvan opsega 1-39."
        )

    if longest_run(numbers) > MAX_RUN:

        raise ArithmeticError(
            "NEXT sadrzi vise od cetiri uzastopna broja."
        )


# ============================================================
# 20. EGZAKTNA PRETRAGA INTERFERENTNOG MAKSIMUMA
#
# Trougaona nejednakost:
#
# |suma b_r A_r| <= suma |b_r| |A_r|
#
# Za svaki nedovrseni prefiks koristi se najveci
# moguci proizvod preostalih faktora svakog reda.
#
# Ta granica vazi i za destruktivnu interferenciju.
#
# Zavrsne amplitude kandidata racuna Qiskit.
# ============================================================

def exact_interference_map(
    factors,
    coefficients,
    operator,
    max_run=MAX_RUN
):

    orders, width = factors.shape

    if orders != ORDERS:

        raise ValueError(
            "Neispravan broj dijagrama."
        )

    if width < K:

        raise ValueError(
            "Premalo brojeva za sedmorku."
        )

    if np.any(factors <= 0.0):

        raise ArithmeticError(
            "Faktori moraju biti pozitivni."
        )

    bounds = suffix_product_bounds(
        factors,
        K
    )

    absolute_coefficients = np.abs(
        quantum_complex_coefficients(
            coefficients,
            operator
        )
    )

    best_score = -1.0
    best_indices = None
    best_amplitude = None
    best_diagrams = None

    evaluated = 0
    pruned = 0

    # --------------------------------------------------------
    # Funkcija za kvantno ocenjivanje kompletnih kandidata.
    # --------------------------------------------------------

    def evaluate_candidates(
        candidates,
        diagram_values
    ):

        nonlocal best_score
        nonlocal best_indices
        nonlocal best_amplitude
        nonlocal best_diagrams
        nonlocal evaluated

        if len(candidates) == 0:
            return

        amplitudes = quantum_coherent_amplitudes(
            diagram_values,
            coefficients,
            operator
        )

        scores = np.abs(
            amplitudes
        ) ** 2

        evaluated += len(candidates)

        index = int(
            np.argmax(scores)
        )

        score = float(
            scores[index]
        )

        candidate = tuple(
            int(value)
            for value in candidates[index]
        )

        if (
            score > best_score
            or (
                score == best_score
                and (
                    best_indices is None
                    or candidate < best_indices
                )
            )
        ):

            best_score = score
            best_indices = candidate

            best_amplitude = complex(
                amplitudes[index]
            )

            best_diagrams = (
                diagram_values[index].copy()
            )

    # --------------------------------------------------------
    # Pocetna donja granica.
    #
    # Kandidati nastaju iz svakog pojedinacnog dijagrama.
    # Konacni izbor uvek koristi koherentnu amplitudu.
    # --------------------------------------------------------

    initial_candidates = set()

    for order in range(ORDERS):

        ranked = np.argsort(
            -factors[order],
            kind="stable"
        )

        candidate = tuple(
            sorted(
                int(index)
                for index in ranked[:K]
            )
        )

        if longest_run(candidate) <= max_run:

            initial_candidates.add(
                candidate
            )

    if initial_candidates:

        candidates = np.asarray(
            sorted(initial_candidates),
            dtype=np.int16
        )

        values = np.prod(
            factors[:, candidates],
            axis=2
        ).T

        evaluate_candidates(
            candidates,
            values
        )

    # --------------------------------------------------------
    # Egzaktna pretraga po rastucim prefiksima.
    # --------------------------------------------------------

    def explore(
        prefixes,
        products,
        runs
    ):

        nonlocal pruned

        depth = prefixes.shape[1]

        if depth == K:

            evaluate_candidates(
                prefixes,
                products
            )

            return

        remaining_after = (
            K - depth - 1
        )

        maximum_index = (
            width - remaining_after - 1
        )

        for start in range(
            0,
            len(prefixes),
            PREFIX_BATCH
        ):

            end = min(
                start + PREFIX_BATCH,
                len(prefixes)
            )

            current = prefixes[
                start:end
            ]

            current_products = products[
                start:end
            ]

            current_runs = runs[
                start:end
            ]

            if depth == 0:

                last = np.full(
                    len(current),
                    -1,
                    dtype=np.int16
                )

            else:

                last = current[:, -1]

            possible = np.arange(
                maximum_index + 1,
                dtype=np.int16
            )

            valid = (
                possible[None, :]
                >
                last[:, None]
            )

            row_indices, candidate_indices = (
                np.nonzero(valid)
            )

            if len(row_indices) == 0:
                continue

            numbers = possible[
                candidate_indices
            ]

            new_runs = np.where(
                numbers == last[row_indices] + 1,
                current_runs[row_indices] + 1,
                1
            ).astype(np.int16)

            allowed = (
                new_runs <= max_run
            )

            if not np.any(allowed):
                continue

            row_indices = row_indices[
                allowed
            ]

            numbers = numbers[
                allowed
            ]

            new_runs = new_runs[
                allowed
            ]

            new_products = (
                current_products[row_indices]
                *
                factors[:, numbers].T
            )

            # Gornja granica amplitude svakog nastavka.

            possible_products = (
                new_products
                *
                bounds[
                    numbers.astype(np.int64) + 1,
                    remaining_after,
                    :
                ]
            )

            upper_amplitudes = np.sum(
                possible_products
                *
                absolute_coefficients[None, :],
                axis=1
            )

            upper_scores = (
                upper_amplitudes ** 2
            )

            if best_score >= 0.0:

                # Mala zastita od numerickog potcenjivanja
                # gornje granice.

                keep = (
                    upper_scores
                    >=
                    best_score * (1.0 - 1.0e-12)
                )

                pruned += int(
                    np.count_nonzero(~keep)
                )

                if not np.any(keep):
                    continue

                row_indices = row_indices[keep]
                numbers = numbers[keep]
                new_runs = new_runs[keep]
                new_products = new_products[keep]

                upper_scores = upper_scores[keep]

            new_prefixes = np.column_stack(
                (
                    current[row_indices],
                    numbers
                )
            ).astype(
                np.int16,
                copy=False
            )

            if depth + 1 == K:

                evaluate_candidates(
                    new_prefixes,
                    new_products
                )

            else:

                # Najperspektivnije grane se prve proveravaju.
                # Redosled ne menja matematicki maksimum.

                ordering = np.argsort(
                    -upper_scores,
                    kind="stable"
                )

                explore(
                    new_prefixes[ordering],
                    new_products[ordering],
                    new_runs[ordering]
                )

    explore(
        np.empty(
            (1, 0),
            dtype=np.int16
        ),
        np.ones(
            (1, ORDERS),
            dtype=np.float64
        ),
        np.zeros(
            1,
            dtype=np.int16
        )
    )

    if best_indices is None:

        raise ArithmeticError(
            "Nije pronadjena dozvoljena sedmorka."
        )

    if best_score <= 0.0:

        raise ArithmeticError(
            "Maksimalna interferentna masa nije pozitivna."
        )

    return (
        best_indices,
        best_score,
        best_amplitude,
        best_diagrams,
        evaluated,
        pruned
    )


# ============================================================
# 21. PROVERA KVANTNOG INTERFEROMETRA
#
# Nezavisno poredjenje sa analitickim izrazom.
# ============================================================

def verify_quantum_interference():

    diagrams = np.asarray(
        [
            [1.00, 0.00, 0.00, 0.00],
            [0.00, 1.00, 0.00, 0.00],
            [0.00, 0.00, 1.00, 0.00],
            [0.00, 0.00, 0.00, 1.00],
            [0.31, 0.62, 0.47, 0.18],
            [0.24, 0.81, 0.36, 0.57],
            [0.73, 0.15, 0.92, 0.41],
        ],
        dtype=np.float64
    )

    for coupling in (
        0.0,
        0.5,
        1.0,
        1.6
    ):

        coefficients = perturbative_coefficients(
            coupling
        )

        for phase in (
            0.0,
            math.pi / 4.0,
            math.pi / 2.0,
            math.pi
        ):

            operator = build_quantum_interferometer(
                phase
            )

            measured = quantum_coherent_amplitudes(
                diagrams,
                coefficients,
                operator
            )

            expected = diagrams @ (
                coefficients
                *
                np.exp(
                    1j
                    *
                    phase
                    *
                    np.arange(ORDERS)
                )
            )

            if not np.allclose(
                measured,
                expected,
                atol=TOL,
                rtol=0.0
            ):

                raise ArithmeticError(
                    "Qiskit koherentno sabiranje nije ispravno."
                )

    # Provera destruktivne interferencije.

    cancellation = np.asarray(
        [
            [1.0, 1.0, 0.0, 0.0]
        ],
        dtype=np.float64
    )

    operator = build_quantum_interferometer(
        math.pi
    )

    coefficients = np.ones(
        ORDERS,
        dtype=np.float64
    )

    amplitude = quantum_coherent_amplitudes(
        cancellation,
        coefficients,
        operator
    )[0]

    if abs(amplitude) > TOL:

        raise ArithmeticError(
            "Destruktivna interferencija nije ispravna."
        )


# ============================================================
# 22. PROVERA ELEMENTARNIH SIMETRICNIH POLINOMA
# ============================================================

def verify_symmetric_polynomial():

    values = np.asarray(
        [
            0.21,
            0.43,
            0.17,
            0.82,
            0.36,
            0.59,
            0.74,
            0.28,
            0.66,
            0.91
        ],
        dtype=np.float64
    )

    for degree in (
        0,
        1,
        2,
        4,
        7,
        10
    ):

        expected = 0.0

        for indices in combinations(
            range(len(values)),
            degree
        ):

            product = 1.0

            for index in indices:

                product *= values[index]

            expected += product

        calculated = float(
            elementary_symmetric(
                values,
                degree
            )
        )

        if not math.isclose(
            expected,
            calculated,
            abs_tol=TOL,
            rel_tol=1.0e-10
        ):

            raise ArithmeticError(
                "Elementarni simetricni polinom nije ispravan."
            )


# ============================================================
# 23. EGZAKTNA PROVERA NORMALIZACIJE I MAP MAKSIMUMA
#
# Mali deterministicki prostor od 12 brojeva.
#
# Sve sedmorke se nezavisno izracunavaju.
#
# Poredjenje:
#
# - Gramova normalizacija
# - iscrpna normalizacija
# - analiticka interferencija
# - Qiskit interferencija
# - maksimum dekodera
# ============================================================

def verify_distribution_and_decoder():

    width = 12

    positions = np.arange(
        width,
        dtype=np.float64
    )

    factors = np.empty(
        (ORDERS, width),
        dtype=np.float64
    )

    for order in range(ORDERS):

        factors[order] = (
            0.52
            +
            0.14
            *
            np.sin(
                (order + 1)
                *
                (positions + 0.37)
            )
        )

    norms = elementary_symmetric(
        factors ** 2,
        K
    )

    factors /= norms[:, None] ** (
        1.0 / (2.0 * K)
    )

    gram = diagram_gram(
        factors[None, :, :]
    )

    if not np.allclose(
        np.diag(gram[0]),
        1.0,
        atol=TOL,
        rtol=0.0
    ):

        raise ArithmeticError(
            "Dijagrami nisu pojedinacno normalizovani."
        )

    all_candidates = np.asarray(
        list(
            combinations(
                range(width),
                K
            )
        ),
        dtype=np.int16
    )

    diagram_values = np.prod(
        factors[:, all_candidates],
        axis=2
    ).T

    for phase in (
        0.0,
        math.pi / 3.0,
        math.pi / 2.0,
        2.0 * math.pi / 3.0
    ):

        coefficients = perturbative_coefficients(
            1.20
        )

        operator = build_quantum_interferometer(
            phase
        )

        complex_coefficients = (
            quantum_complex_coefficients(
                coefficients,
                operator
            )
        )

        partition = float(
            partition_function(
                gram,
                complex_coefficients
            )[0]
        )

        analytic_coefficients = (
            coefficients
            *
            np.exp(
                1j
                *
                phase
                *
                np.arange(ORDERS)
            )
        )

        analytic_amplitudes = (
            diagram_values @ analytic_coefficients
        )

        analytic_scores = (
            np.abs(analytic_amplitudes) ** 2
        )

        exhaustive_partition = float(
            analytic_scores.sum()
        )

        if not math.isclose(
            partition,
            exhaustive_partition,
            abs_tol=TOL,
            rel_tol=1.0e-10
        ):

            raise ArithmeticError(
                "Gramova normalizacija nije ispravna."
            )

        normalized_sum = float(
            np.sum(
                analytic_scores / partition
            )
        )

        if not math.isclose(
            normalized_sum,
            1.0,
            abs_tol=TOL,
            rel_tol=0.0
        ):

            raise ArithmeticError(
                "Raspodela sedmorki nije normalizovana."
            )

        measured = quantum_coherent_amplitudes(
            diagram_values,
            coefficients,
            operator
        )

        if not np.allclose(
            measured,
            analytic_amplitudes,
            atol=TOL,
            rtol=0.0
        ):

            raise ArithmeticError(
                "Kvantne amplitude kandidata nisu ispravne."
            )

        for max_run in (
            2,
            3,
            4,
            7
        ):

            allowed = np.asarray(
                [
                    longest_run(candidate) <= max_run
                    for candidate in all_candidates
                ],
                dtype=bool
            )

            if not np.any(allowed):
                continue

            expected_maximum = float(
                np.max(
                    analytic_scores[allowed]
                )
            )

            (
                indices,
                score,
                amplitude,
                diagrams,
                _,
                _
            ) = exact_interference_map(
                factors,
                coefficients,
                operator,
                max_run=max_run
            )

            if longest_run(indices) > max_run:

                raise ArithmeticError(
                    "Dekoder nije postovao ogranicenje niza."
                )

            if not math.isclose(
                score,
                expected_maximum,
                abs_tol=TOL,
                rel_tol=1.0e-10
            ):

                raise ArithmeticError(
                    "MAP maksimum se razlikuje od iscrpne pretrage."
                )

            reconstructed = np.prod(
                factors[:, list(indices)],
                axis=1
            )

            if not np.allclose(
                reconstructed,
                diagrams,
                atol=TOL,
                rtol=0.0
            ):

                raise ArithmeticError(
                    "Rekonstrukcija dijagrama nije ispravna."
                )

            expected_amplitude = (
                reconstructed @ analytic_coefficients
            )

            if not np.isclose(
                amplitude,
                expected_amplitude,
                atol=TOL,
                rtol=0.0
            ):

                raise ArithmeticError(
                    "Rekonstrukcija amplitude nije ispravna."
                )


# ============================================================
# 24. ZAVRSNI NEXT NA CELOJ ISTORIJI
#
# Svi raspolozivi istorijski prelazi ucestvuju
# u ucenju zavrsnih propagatora.
#
# Poslednja tri kola predstavljaju izvore
# za tri reda perturbativnog razvoja.
# ============================================================

def final_next(
    states,
    parameters
):

    model = fit_interaction_model(
        states
    )

    target_indices = np.asarray(
        [len(states)],
        dtype=np.int64
    )

    signals = interaction_signals(
        model,
        states,
        target_indices
    )

    factors = diagram_factors(
        model,
        signals,
        parameters.signal
    )[0]

    gram = diagram_gram(
        factors[None, :, :]
    )

    if not np.allclose(
        np.diag(gram[0]),
        1.0,
        atol=TOL,
        rtol=0.0
    ):

        raise ArithmeticError(
            "Zavrsni dijagrami nisu normalizovani."
        )

    eigenvalues = np.linalg.eigvalsh(
        gram[0]
    )

    if np.min(eigenvalues) < -TOL:

        raise ArithmeticError(
            "Gramova matrica nije pozitivno semidefinitna."
        )

    coefficients = perturbative_coefficients(
        parameters.coupling
    )

    operator = build_quantum_interferometer(
        parameters.phase
    )

    complex_coefficients = (
        quantum_complex_coefficients(
            coefficients,
            operator
        )
    )

    partition = float(
        partition_function(
            gram,
            complex_coefficients
        )[0]
    )

    (
        indices,
        score,
        amplitude,
        diagrams,
        evaluated,
        pruned
    ) = exact_interference_map(
        factors,
        coefficients,
        operator,
        max_run=MAX_RUN
    )

    prediction = tuple(
        index + 1
        for index in indices
    )

    validate_prediction(
        prediction
    )

    probability = (
        score / partition
    )

    if not 0.0 < probability <= 1.0 + TOL:

        raise ArithmeticError(
            "Neispravna NEXT verovatnoca."
        )

    log_probability = math.log(
        probability
    )

    # Direktna Qiskit provera samo izabrane sedmorke.

    selected_diagrams = np.prod(
        factors[:, list(indices)],
        axis=1
    )

    direct_amplitude = (
        quantum_coherent_amplitudes(
            selected_diagrams[None, :],
            coefficients,
            operator
        )[0]
    )

    if not np.isclose(
        direct_amplitude,
        amplitude,
        atol=1.0e-12,
        rtol=1.0e-10
    ):

        raise ArithmeticError(
            "Direktna NEXT amplituda se razlikuje od dekodera."
        )

    direct_probability = (
        abs(direct_amplitude) ** 2
        /
        partition
    )

    if not math.isclose(
        direct_probability,
        probability,
        abs_tol=1.0e-16,
        rel_tol=1.0e-10
    ):

        raise ArithmeticError(
            "NEXT verovatnoca nije ispravno rekonstruisana."
        )

    # Doprinos svakog reda pre koherentnog sabiranja.

    diagram_amplitudes = (
        diagrams * complex_coefficients
    )

    coherent_mass = float(
        abs(np.sum(diagram_amplitudes)) ** 2
    )

    incoherent_mass = float(
        np.sum(
            np.abs(diagram_amplitudes) ** 2
        )
    )

    interference_mass = (
        coherent_mass - incoherent_mass
    )

    if DETAILS:

        print()
        print("Zavrsna Feynman dijagnostika")

        print(
            f"Istorijski prelazi: {len(states) - 1}"
        )

        print(
            f"Sprezanje g: "
            f"{parameters.coupling:.6f}"
        )

        print(
            f"Relativna faza: "
            f"{parameters.phase:.8f}"
        )

        print(
            f"Intenzitet signala: "
            f"{parameters.signal:.6f}"
        )

        for order, value in enumerate(
            diagram_amplitudes
        ):

            print(
                f"Red {order} | "
                f"Re {value.real:.12e} | "
                f"Im {value.imag:.12e}"
            )

        print(
            f"Koherentna masa: "
            f"{coherent_mass:.12e}"
        )

        print(
            f"Nekoherentna masa: "
            f"{incoherent_mass:.12e}"
        )

        print(
            f"Interferentni doprinos: "
            f"{interference_mass:.12e}"
        )

        print(
            f"Particiona funkcija: "
            f"{partition:.12e}"
        )

        print(
            f"Qiskit ocenjivanja kandidata: "
            f"{evaluated}"
        )

        print(
            f"Odsecene grane pretrage: "
            f"{pruned}"
        )

        print(
            f"Ukupan prostor sedmorki: "
            f"{TOTAL_COMBINATIONS}"
        )

        print(
            f"NEXT P: {probability:.12e}"
        )

        print(
            f"NEXT log P: {log_probability:.10f}"
        )

        print(
            f"Najduzi uzastopni niz: "
            f"{longest_run(prediction)}"
        )

    return (
        prediction,
        log_probability,
        diagram_amplitudes,
        factors
    )


# ============================================================
# 25. OBRADA JEDNOG CSV-a
# ============================================================

def process_file(path):

    draws = load_csv(
        path
    )

    states = encode_draws(
        draws
    )

    train_end, validation_end = (
        chronological_split(
            len(states)
        )
    )

    parameters, validation_nll = (
        select_parameters(
            states,
            draws,
            train_end,
            validation_end
        )
    )

    test_nll = evaluate_test(
        states,
        draws,
        validation_end,
        parameters
    )

    (
        prediction,
        log_probability,
        diagram_amplitudes,
        factors
    ) = final_next(
        states,
        parameters
    )

    if DETAILS:

        print()
        print(f"CSV: {path.name}")

        print(
            f"Ukupno kola: {len(states)}"
        )

        print(
            f"Trening: {train_end}"
        )

        print(
            f"Validacija: "
            f"{validation_end - train_end}"
        )

        print(
            f"Test: "
            f"{len(states) - validation_end}"
        )

    return Result(
        filename=path.name,
        parameters=parameters,
        validation_nll=validation_nll,
        test_nll=test_nll,
        prediction=prediction,
        log_probability=log_probability,
        diagram_amplitudes=diagram_amplitudes,
        next_factors=factors
    )


# ============================================================
# 26. PROVERA ISTIH NEXT KOMBINACIJA
#
# Proveravaju se:
#
# - nauceni faktori dijagrama
# - kompleksne amplitude
# - izabrani perturbativni parametri
#
# Rezultati se ne menjaju vestacki.
# ============================================================

def check_duplicate_predictions(results):

    for first, second in combinations(
        results,
        2
    ):

        if first.prediction != second.prediction:
            continue

        factor_difference = float(
            np.max(
                np.abs(
                    first.next_factors
                    -
                    second.next_factors
                )
            )
        )

        amplitude_difference = float(
            np.max(
                np.abs(
                    first.diagram_amplitudes
                    -
                    second.diagram_amplitudes
                )
            )
        )

        same_parameters = (
            first.parameters
            ==
            second.parameters
        )

        print()
        print("PROVERA ISTOG NEXT REZULTATA")
        print(first.filename)
        print(second.filename)

        if (
            factor_difference <= TOL
            and amplitude_difference <= TOL
            and same_parameters
        ):

            print(
                "Upozorenje: gotovo identicni dijagrami i parametri."
            )

        else:

            print(
                "Razlicite konstrukcije imaju isti NEXT maksimum."
            )

        if DETAILS:

            print(
                f"Razlika faktora: "
                f"{factor_difference:.12e}"
            )

            print(
                f"Razlika amplituda: "
                f"{amplitude_difference:.12e}"
            )

            print(
                f"Isti parametri: {same_parameters}"
            )


# ============================================================
# 27. KRATAK ISPIS
# ============================================================

def print_result(result):

    formatted = " ".join(
        f"{number:02d}"
        for number in result.prediction
    )

    print()
    print(result.filename)

    print(
        f"VALIDACIJA | NLL "
        f"{result.validation_nll:.8f}"
    )

    print(
        f"TEST       | NLL "
        f"{result.test_nll:.8f}"
    )

    print(
        f"NEXT       | {formatted}"
    )


# ============================================================
# 28. MAIN
# ============================================================

def main():

    print("=" * 66)
    print("Quantum Feynman Diagram V1")
    print("Perturbative Expansion | Orders 0-3")
    print("Qiskit Coherent Amplitudes | Exact Interference MAP")
    print("=" * 66)

    # Ugradjene matematicke i kvantne provere.

    verify_quantum_interference()

    verify_symmetric_polynomial()

    verify_distribution_and_decoder()

    if DETAILS:

        print("Qiskit interferencija: OK")
        print("Destruktivna interferencija: OK")
        print("Simetricni polinomi: OK")
        print("Gramova normalizacija: OK")
        print("Egzaktni MAP maksimum: OK")

    results = []

    for path in FILES:

        result = process_file(
            path
        )

        results.append(
            result
        )

        print_result(
            result
        )

    check_duplicate_predictions(
        results
    )

    print()
    print("=" * 66)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Feynman Diagram V1
Perturbative Expansion | Orders 0-3
Qiskit Coherent Amplitudes | Exact Interference MAP
==================================================================

loto7_4736_k99.csv
VALIDACIJA | NLL 16.54637281
TEST       | NLL 16.54514822
NEXT       | 07 08 11 23 26 34 37

loto7_4736_k99_loto_2990.csv
VALIDACIJA | NLL 16.56141026
TEST       | NLL 16.55244357
NEXT       | 08 21 22 23 34 37 39

loto7_4736_k99_loto_plus_1746.csv
VALIDACIJA | NLL 16.57013389
TEST       | NLL 16.55239260
NEXT       | 02 07 18 29 31 34 39

==================================================================
"""



"""
1. Feynman Diagram 
Korisna ideja je sabiranje amplituda različitih interakcionih dijagrama.
- Direktne interakcije između brojeva.
- Posredne interakcije preko drugih brojeva.
- Interakcije višeg reda između više istorijskih kola.
- Qiskit koherentno sabira amplitude različitih dijagrama pre izračunavanja verovatnoća.
Posebnost metode je perturbativni razvoj interakcija različitog reda.


V1 koristi perturbativni razvoj do trećeg reda i koherentno sabiranje amplituda različitih dijagrama.

Red	    Doprinos predikciji
0	    Osnovna naučena raspodela
1	    Direktne istorijske interakcije
2	    Interakcije preko jednog posrednog broja
3	    Interakcije preko dva posredna broja


Qiskit uvodi relativne faze i koherentno sabira četiri amplitude svake sedmorke. 
Konstruktivna i destruktivna interferencija neposredno menjaju konačnu predikciju.


Quantum deo — Qiskit izvršava fazne rotacije i Hadamardove transformacije nad četiri amplitude dijagrama. Njegov kompleksni izlaz neposredno određuje verovatnoću kandidata tokom validacije, testa i izbora NEXT-a.

Klasični deo — učenje vremenskog propagatora, konstrukcija perturbativnih članova, normalizacija Gramovom matricom i egzaktna pretraga sa matematičkim granicama.

Matematički sam pregledao konstrukciju interferencije, normalizaciju i granice dekodera. Ugrađene su nezavisne provere na smanjenom kombinatornom prostoru.
"""
