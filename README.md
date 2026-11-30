# ⚛️ NeuroSpin-Q: Motor de IA Híbrido Spintrônico-Quântico

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python)
![NumPy](https://img.shields.io/badge/NumPy-DOD%20Core-013243?style=for-the-badge&logo=numpy)
![SciPy](https://img.shields.io/badge/SciPy-COBYLA%20%2F%20Expm-8CAAE6?style=for-the-badge&logo=scipy)
![Architecture](https://img.shields.io/badge/Architecture-Hybrid%20OOP%20%2B%20DOD-success?style=for-the-badge)
![Physics](https://img.shields.io/badge/Physics-Spintronics%20%26%20QML-purple?style=for-the-badge)

**NeuroSpin-Q** é um motor de Inteligência Artificial construído do zero que substitui neurônios escalares clássicos e *backpropagation* por **evolução unitária em espaços de Hilbert ($\mathbb{C}^{2^n}$)**, **dinâmica spintrônica (Hamiltoniano de Zeeman)** e **mecânica estatística de sistemas abertos (Matriz Densidade e decoerência por fônons)**.

Projetado com uma **Arquitetura Híbrida**, o sistema combina **Padrões de Projeto (GoF)** na camada de orquestração com **Design Orientado a Dados (DOD)** no núcleo matemático — reduzindo a complexidade de memória de $O(4^n)$ para $O(2^n)$ e permitindo inferência em dezenas de milhares de amostras em milissegundos na CPU.

---

## 📐 Arquitetura do Sistema (Fluxo dos 6 Ciclos)

```mermaid
flowchart TD
    A[Dados Clássicos CSV / Sensores IoT] --> B[Ciclo 1: MinMaxScaler + BlochEncoderAdapter]
    B -->|Tensor Contíguo B x 2^n| C[Ciclo 2: Camadas Unitárias U3 + CNOT In-Place]
    C --> D[Ciclo 3: SpintronicHardwareFacade / Zeeman H_Z]
    D --> E[Ciclo 6: DecoherenceCircuitBreaker / Fônons k_B·T]
    E -->|T > T_max| X[RuntimeError: Colapso Térmico]
    E -->|T <= T_max| F[Ciclo 4: Matriz Densidade ρ & Evolução de von Neumann]
    F --> G[Ciclo 5: Leitura Spintrônica / Singleto & Tripleto]
    G --> H[Binary Cross-Entropy Loss]
    H -->|Otimizador COBYLA| C
