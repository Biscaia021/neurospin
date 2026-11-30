import time
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize
from typing import Tuple

HBAR = 1.054571817e-34
MU_B = 9.2740100783e-24
K_B = 1.380649e-23
G_ELECTRON = 2.002319

SIGMA_X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
SIGMA_Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
SIGMA_Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)



def encode_batch_bloch(X: np.ndarray) -> np.ndarray:
    """
    Codifica um lote inteiro X (B, n_qubits) em um tensor contíguo (B, 2, 2, ..., 2).
    Executa uma única vez antes do treinamento.
    """
    batch_size, n_qubits = X.shape
    theta = np.clip(X, 0.0, 1.0) * np.pi
    c = np.cos(theta * 0.5).astype(np.complex128)
    s = np.sin(theta * 0.5).astype(np.complex128)

    psi = np.stack([c[:, 0], s[:, 0]], axis=-1)

    for q in range(1, n_qubits):
        q_vec = np.stack([c[:, q], s[:, q]], axis=-1)
        psi = psi[..., np.newaxis] * q_vec[:, *([np.newaxis] * q), :]

    return np.ascontiguousarray(psi)


def apply_single_qubit_gate_batch(psi: np.ndarray, U: np.ndarray, target: int) -> np.ndarray:
    """Aplica matriz 2x2 diretamente no eixo do qubit alvo para todo o lote."""
    axis = target + 1
    out = np.tensordot(psi, U, axes=([axis], [1]))
    return np.moveaxis(out, -1, axis)


def apply_cnot_batch_inplace(psi: np.ndarray, control: int, target: int, n_qubits: int) -> np.ndarray:
    """Aplica CNOT via troca direta de fatias na memória (zero multiplicação de matrizes)."""
    idx_0 = [slice(None)] * (n_qubits + 1)
    idx_1 = [slice(None)] * (n_qubits + 1)
    idx_0[control + 1] = 1
    idx_0[target + 1] = 0
    idx_1[control + 1] = 1
    idx_1[target + 1] = 1

    t0, t1 = tuple(idx_0), tuple(idx_1)
    tmp = psi[t0].copy()
    psi[t0] = psi[t1]
    psi[t1] = tmp
    return psi


def build_u3_matrix(theta: float, phi: float, lam: float) -> np.ndarray:
    """Constrói matriz unitária 2x2 da porta U3."""
    c = np.cos(theta * 0.5)
    s = np.sin(theta * 0.5)
    return np.array([
        [c, -np.exp(1j * lam) * s],
        [np.exp(1j * phi) * s, np.exp(1j * (phi + lam)) * c]
    ], dtype=np.complex128)



class MinMaxScaler:
    def __init__(self):
        self.min_ = None
        self.max_ = None

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        self.min_ = X.min(axis=0)
        self.max_ = X.max(axis=0)
        return self.transform(X)

    def transform(self, X: np.ndarray) -> np.ndarray:
        denom = np.where(self.max_ - self.min_ == 0, 1.0, self.max_ - self.min_)
        return np.clip((X - self.min_) / denom, 0.0, 1.0)


class SpintronicHardwareFacade:
    """Facade: Calcula apenas o operador 2x2 de Zeeman (fatorável por qubit)."""
    def __init__(self, B_tesla: Tuple[float, float, float], dt: float):
        coeff = 0.5 * G_ELECTRON * MU_B
        H_single = coeff * (B_tesla[0] * SIGMA_X + B_tesla[1] * SIGMA_Y + B_tesla[2] * SIGMA_Z)
        self.U_zeeman_1q = expm((-1j / HBAR) * H_single * dt)


class NeuroSpinQDODClassifier:
    """
    Motor Híbrido:
    - Orquestração e proteção térmica em OOP.
    - Inferência e treinamento em fluxo contínuo orientado a dados (DOD).
    """
    def __init__(self, n_features: int, temp_kelvin: float = 0.015, B_tesla=(0.0, 0.0, 1.5), dt=1e-11):
        self.n_qubits = n_features
        self.temp_kelvin = temp_kelvin
        self.max_temp_kelvin = 0.05
        self.hw_facade = SpintronicHardwareFacade(B_tesla, dt)

        # 2 camadas de U3 por qubit -> 2 * n_qubits * 3 parâmetros contíguos
        rng = np.random.default_rng(42)
        self.weights = rng.uniform(0.0, np.pi, size=(2 * n_features * 3,))

    def _check_thermal_circuit_breaker(self) -> float:
        gamma = K_B * self.temp_kelvin
        max_gamma = K_B * self.max_temp_kelvin
        if gamma > max_gamma:
            raise RuntimeError(f"Colapso térmico! T={self.temp_kelvin}K excede {self.max_temp_kelvin}K.")
        return 0.08 * (gamma / max_gamma)

    def _forward_encoded(self, psi_init: np.ndarray, weights: np.ndarray, noise_prob: float) -> np.ndarray:
        """Hot Loop: Executa todo o lote sem alocar objetos ou matrizes 2^n x 2^n."""
        psi = psi_init.copy()
        n = self.n_qubits
        w = weights.reshape(2, n, 3)

        # Camada 1: Portas U3
        for q in range(n):
            U = build_u3_matrix(w[0, q, 0], w[0, q, 1], w[0, q, 2])
            psi = apply_single_qubit_gate_batch(psi, U, target=q)

        # Entrelaçamento em anel: CNOT in-place
        for q in range(n):
            psi = apply_cnot_batch_inplace(psi, control=q, target=(q + 1) % n, n_qubits=n)

        # Camada 2: Portas U3 + Evolução de Zeeman combinadas
        U_z = self.hw_facade.U_zeeman_1q
        for q in range(n):
            U = U_z @ build_u3_matrix(w[1, q, 0], w[1, q, 1], w[1, q, 2])
            psi = apply_single_qubit_gate_batch(psi, U, target=q)

        # Medição no qubit 0: soma de |psi|^2 onde qubit 0 == |1>
        sum_axes = tuple(range(1, n))
        p1_pure = np.sum(np.abs(psi[:, 1, ...]) ** 2, axis=sum_axes)

        # Canal despolarizante térmico exato
        p1 = (1.0 - noise_prob) * p1_pure + 0.5 * noise_prob
        return np.clip(p1, 1e-7, 1.0 - 1e-7)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        noise_prob = self._check_thermal_circuit_breaker()
        psi_init = encode_batch_bloch(X)
        return self._forward_encoded(psi_init, self.weights, noise_prob)

    def fit(self, X: np.ndarray, y: np.ndarray, maxiter: int = 150, verbose: bool = True):
        noise_prob = self._check_thermal_circuit_breaker()
        psi_train = encode_batch_bloch(X)
        iter_count = [0]

        if verbose:
            print(f"Treinando NeuroSpin-Q DOD ({self.n_qubits} qubits | lote={len(y):,} amostras)...")
        t0 = time.perf_counter()

        def loss_fn(w):
            iter_count[0] += 1
            p1 = self._forward_encoded(psi_train, w, noise_prob)
            loss = -np.mean(y * np.log(p1) + (1.0 - y) * np.log(1.0 - p1))
            if verbose and (iter_count[0] % 25 == 0 or iter_count[0] == 1):
                acc = np.mean((p1 >= 0.5) == y) * 100.0
                print(f"  [Iter {iter_count[0]:3d}] Loss: {loss:.4f} | Acurácia: {acc:5.1f}%")
            return float(loss)

        res = minimize(loss_fn, self.weights, method="COBYLA", options={"maxiter": maxiter})
        self.weights = res.x
        elapsed = time.perf_counter() - t0
        if verbose:
            print(f"Concluído em {elapsed:.2f}s | Loss Final: {res.fun:.4f}\n")



def compute_classification_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5):
    """Calcula Matriz de Confusão, Precision, Recall, F1 e Brier Score."""
    preds = (probs >= threshold).astype(int)
    y_int = y_true.astype(int)

    tp = int(np.sum((preds == 1) & (y_int == 1)))
    tn = int(np.sum((preds == 0) & (y_int == 0)))
    fp = int(np.sum((preds == 1) & (y_int == 0)))
    fn = int(np.sum((preds == 0) & (y_int == 1)))

    acc = (tp + tn) / len(y_int)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    brier = float(np.mean((probs - y_true) ** 2))

    print("=== 1. MÉTRICAS DE CLASSIFICAÇÃO (TESTE) ===")
    print(f"  Matriz de Confusão: TP={tp:,} | TN={tn:,} | FP={fp:,} | FN={fn:,}")
    print(f"  Acurácia : {acc*100:.2f}%")
    print(f"  Precision: {precision*100:.2f}% | Recall: {recall*100:.2f}% | F1-Score: {f1*100:.2f}%")
    print(f"  Brier Score (calibração): {brier:.4f} (chute aleatório = 0.2500)\n")


def check_physical_integrity(model: NeuroSpinQDODClassifier, X_sample: np.ndarray):
    """Audita unitaridade (U†U = I) e conservação de norma (||psi||^2 = 1)."""
    print("=== 2. CHECAGEM FÍSICA DO SIMULADOR ===")
    U_z = model.hw_facade.U_zeeman_1q
    U_0 = build_u3_matrix(*model.weights[:3])
    err_z = np.max(np.abs(U_z.conj().T @ U_z - np.eye(2)))
    err_u3 = np.max(np.abs(U_0.conj().T @ U_0 - np.eye(2)))

    psi = encode_batch_bloch(X_sample[:100])
    norms = np.sum(np.abs(psi) ** 2, axis=tuple(range(1, model.n_qubits + 1)))
    err_norm = np.max(np.abs(norms - 1.0))

    print(f"  Erro de Unitaridade Zeeman (U†U - I): {err_z:.2e}")
    print(f"  Erro de Unitaridade U3     (U†U - I): {err_u3:.2e}")
    print(f"  Erro de Norma do Estado (||psi||²-1): {err_norm:.2e}")
    assert err_z < 1e-12 and err_u3 < 1e-12 and err_norm < 1e-12, "Falha de integridade física!"
    print("  Status: APROVADO (Conservação de probabilidade garantida)\n")


def sanity_check_shuffled_labels(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray):
    """Se embaralhar os rótulos de treino, a acurácia no teste deve cair para ~50%."""
    print("=== 3. TESTE DE SANIDADE (RÓTULOS EMBARALHADOS) ===")
    rng = np.random.default_rng(123)
    y_shuffled = rng.permutation(y_train)

    dummy_model = NeuroSpinQDODClassifier(n_features=X_train.shape[1], temp_kelvin=0.015)
    dummy_model.fit(X_train[:1000], y_shuffled[:1000], maxiter=60, verbose=False)
    probs = dummy_model.predict_proba(X_test[:2000])
    acc = np.mean((probs >= 0.5) == y_test[:2000]) * 100.0
    print(f"  Acurácia com rótulos aleatórios: {acc:.2f}% (esperado: ~50%)\n")


def load_csv_dataset(filepath: str) -> Tuple[np.ndarray, np.ndarray]:
    data = np.loadtxt(filepath, delimiter=",", skiprows=1)
    return data[:, :-1], data[:, -1].astype(np.float64)




if __name__ == "__main__":
    # 1. Carrega o CSV pesado
    X_raw, y = load_csv_dataset("neurospin_iot_dataset_100k.csv")

    # 2. Normaliza e divide Treino (5.000) e Teste (20.000)
    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_raw[:5000])
    y_train = y[:5000]

    X_test = scaler.transform(X_raw[5000:25000])
    y_test = y[5000:25000]

    # 3. Treina o motor otimizado
    model = NeuroSpinQDODClassifier(n_features=X_train.shape[1], temp_kelvin=0.015)
    model.fit(X_train, y_train, maxiter=150)

    # 4. Inferência em 20.000 amostras inéditas
    t0 = time.perf_counter()
    probs_test = model.predict_proba(X_test)
    elapsed_inf = time.perf_counter() - t0
    print(f"Inferência em {len(y_test):,} amostras: {elapsed_inf:.3f}s\n")

    # 5. Validação completa
    compute_classification_metrics(y_test, probs_test)
    check_physical_integrity(model, X_test)
    sanity_check_shuffled_labels(X_train, y_train, X_test, y_test)