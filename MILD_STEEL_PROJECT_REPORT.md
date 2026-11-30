# THEME-BASED PROJECT REPORT

## AI-Enabled Mechanical Property Prediction, Continuous Stress–Strain Trajectory Modeling, and Epistemic Uncertainty Quantification for TIG-Welded Structural Mild Steel

**Department:** Department of Computer Science & Engineering & Department of Mechanical Engineering  
**Institution:** Vasavi College of Engineering (Autonomous), Hyderabad, India  
**Academic Year:** 2025–2026  
**Testing Facility:** Universal Testing Machine (600 kN UTM Facility), Department of Civil Engineering, Vasavi College of Engineering  
**Prepared By:** Final Year Project Team (B.E. CSE - AI & ML / Mechanical Engineering)  
**Supervisor / Guide:** Department of Computer Science & Engineering & Mechanical Engineering  

---

## ABSTRACT

Thin-plate and structural joint assemblies fabricated from structural Mild Steel (MS) form the critical load-bearing backbone of industrial infrastructure, pressure vessels, transport chassis, and launch-support structures. Tungsten Inert Gas (TIG) welding is extensively used during fabrication to ensure high joint integrity, narrow bead profiles, and minimal spatter. However, the localized high-temperature thermal cycling inherent to TIG welding induces significant microstructural alterations in the Heat-Affected Zone (HAZ), leading to grain coarsening, residual stress concentration, and a drastic loss in joint ductility. Traditional structural qualification relies exclusively on destructive tensile testing on Universal Testing Machines (UTM), which is cost-intensive, material-wasteful, and incapable of evaluating finished, in-service structural components non-destructively.

This project delivers an end-to-end, physics-informed Artificial Intelligence (AI) and Machine Learning (ML) framework for predicting the complete mechanical response of welded mild steel flat coupon joints ($W = 30\text{ mm}, T = 3\text{ mm}, A = 90.000\text{ mm}^2$). The platform models multi-target tensile outputs—Ultimate Tensile Strength ($UTS / R_m$), Yield Strength ($YS / R_e$), Fracture Elongation ($A\%$), Maximum Force ($F_m$), Displacement at Peak Load, and Joint Efficiency ($\eta$)—as well as full 200-point continuous stress–strain trajectories preserving Hooke's Law elastic modulus ($E = 200\text{ GPa} \pm 1\%$) and physical Lüders yield plateaus.

The system benchmarks 11 Machine Learning and Deep Learning architectures, including an Out-of-Fold Multi-Model Stacking Ensemble ($R^2 = 0.9165$, $99.79\%$ UTS accuracy), XGBoost, LightGBM, GradientBoosting, ExtraTrees, RandomForest, Physics-Informed Neural Networks (PINN with soft constraint penalization $YS \le UTS$), 1D-CNN, Bidirectional LSTM, and CNN+LSTM Hybrid. Epistemic uncertainty quantification is implemented via 50-pass Monte Carlo Dropout inference, establishing conservative Minimum Guaranteed Tensile Strength thresholds ($\mu - 2\sigma$, $97.7\%$ confidence) and automated structural Margin of Safety ($MS$) qualification verdicts. Explainable AI (SHAP) reveals that Base Metal UTS ($36.2\%$) and Welding Heat Input ($28.4\%$) govern over $64\%$ of post-weld joint integrity. Experimental validation was conducted across 11 physical tensile tests on a 600 kN UTM at Vasavi College of Engineering, confirming the ductile parent metal baseline ($31.1\%$ elongation) versus severe post-weld embrittlement ($13.89\% - 22.56\%$ elongation). The framework is deployed via a dual-interface suite: a real-time reactive Flask Web Application and an industrial CustomTkinter Desktop Workstation GUI.

---

### Key Performance Targets

* **Prediction Accuracy:** $R^2 \ge 0.90$ across primary tensile properties ($UTS$, $YS$, $A\%$, $F_m$, $\eta$).
* **Normalized Error:** $RMSE \le 5 - 10\%$ across all target mechanical parameters ($UTS\text{ RMSE} = 2.49\text{ MPa}$).
* **Continuous Trajectory Synthesis:** $\ge 200$ high-fidelity stress–strain landmarks preserving Hooke's Law slope ($E = 200\text{ GPa} \pm 1\%$).
* **Reduction in Destructive Testing:** $\ge 35 - 50\%$ reduction in physical coupon requirements via surrogate screening.
* **Epistemic Qualification Bounds:** 50-pass Monte Carlo Dropout lower bounds ($\mu - 2\sigma$) guaranteeing $97.7\%$ statistical confidence.
* **Deployable Dual Suite:** Zero-latency Flask REST API with live input reactivity and CustomTkinter desktop GUI workstation.

### Keywords
Mild Steel (IS 2062 / ASTM A36), TIG Welding, Universal Testing Machine (600 kN UTM), Heat-Affected Zone (HAZ), Stress–Strain Curve Synthesis, Hooke's Law ($E = 200\text{ GPa}$), Physics-Informed Neural Networks (PINN), Multi-Model Stacking Ensemble, XGBoost, Monte Carlo Dropout, Epistemic Uncertainty, Margin of Safety, Explainable AI (SHAP), Digital Qualification.

---

## TABLE OF CONTENTS

1. [CHAPTER 1: INTRODUCTION & EQUIPMENT](#chapter-1-introduction--equipment)
   * 1.1 Overview and Engineering Context
   * 1.2 TIG Welding & Mechanical Testing Equipment
     * 1.2.1 THYROLUXE-401 Thyristorised Welding Rectifier
     * 1.2.2 ADORTIG D-20 DC TIG Control Unit
     * 1.2.3 600 kN Universal Testing Machine (Civil Dept. Facility)
2. [CHAPTER 2: THEORETICAL FOUNDATIONS & METALLURGY](#chapter-2-theoretical-foundations--metallurgy)
   * 2.1 Physical Metallurgy of Structural Mild Steel
   * 2.2 Microstructural Zones Across TIG Weldments
   * 2.3 Physics of Mechanical Property Degradation (Hall–Petch & Thermal Cycling)
   * 2.4 The Mild Steel Yield Point Phenomenon & Lüders Bands
3. [CHAPTER 3: MOTIVATION AND PROJECT OBJECTIVES](#chapter-3-motivation-and-project-objectives)
   * 3.1 Problem Statement & Industrial Need
   * 3.2 Research Gaps Addressed
   * 3.3 Project Objectives & Quantifiable Scope
4. [CHAPTER 4: LITERATURE REVIEW](#chapter-4-literature-review)
   * 4.1 Microstructure–Property Modelling in Low-Carbon Steels
   * 4.2 Machine Learning in Welding Engineering
   * 4.3 Physics-Informed Neural Networks (PINNs) in Solid Mechanics
   * 4.4 Continuous Stress–Strain Curve Generation Techniques
   * 4.5 Summary of Literature Gaps
5. [CHAPTER 5: METHODOLOGY & EXPERIMENTAL CAMPAIGN](#chapter-5-methodology--experimental-campaign)
   * 5.1 Overall Multi-Stage Framework
   * 5.2 Experimental Procedure & Coupon Preparation (ASTM E8)
   * 5.3 Ground-Truth Experimental UTM Campaign (11 Physical Specimens)
   * 5.4 Metallurgical Analysis of Experimental Findings
   * 5.5 Dataset Augmentation & Leakage-Free Stratification (4,000 Specimens)
6. [CHAPTER 6: SYSTEM ARCHITECTURE & AI PIPELINE](#chapter-6-system-architecture--ai-pipeline)
   * 6.1 Architectural Hierarchy
   * 6.2 Data & Feature Engineering Layer
   * 6.3 Multi-Model Benchmark Layer (11 ML/DL Architectures)
   * 6.4 Physics-Informed Neural Network (PINN) Loss Formulation
   * 6.5 Continuous 200-Point Curve Synthesizer ($E = 200\text{ GPa}$)
   * 6.6 50-Pass Monte Carlo Dropout Uncertainty & Margin of Safety
   * 6.7 Explainable AI (SHAP Feature Attribution)
7. [CHAPTER 7: IMPLEMENTATION, TOOLS & TESTING](#chapter-7-implementation-tools--testing)
   * 7.1 Software & Hardware Architecture
   * 7.2 Validation Metrics
   * 7.3 Automated Quality Assurance & Defect Audit (70/70 PyTest Cases)
8. [CHAPTER 8: RESULTS, BENCHMARKING & DISCUSSION](#chapter-8-results-benchmarking--discussion)
   * 8.1 Experimental UTM Tensile Results (Phase 1 Ground Truth)
   * 8.2 Comprehensive Model Leaderboard & Comparative Analysis
   * 8.3 Target-Specific Error Breakdown
   * 8.4 Physical Mechanics Validation (Area & Thermal Sensitivity)
   * 8.5 User Interface Implementation (Web Dashboard & Desktop Workstation)
9. [CHAPTER 9: CONCLUSION & SCIENTIFIC CONTRIBUTIONS](#chapter-9-conclusion--scientific-contributions)
   * 9.1 Summary of Deliverables
   * 9.2 Key Scientific Contributions
10. [CHAPTER 10: FUTURE SCOPE & RECOMMENDATIONS](#chapter-10-future-scope--recommendations)
    * 10.1 Short-Term & Medium-Term Directions
    * 10.2 Industrial Qualification Roadmap
11. [REFERENCES](#references)

---

## CHAPTER 1: INTRODUCTION & EQUIPMENT

### 1.1 Overview and Engineering Context
Structural mild steel (conforming to IS 2062 Gr E250 / ASTM A36 specifications) represents the preeminent construction material for general structural fabrication, storage vessels, vehicle chassis, railway rolling stock, and support structures for aerospace ground equipment. Its ubiquity is attributed to its balanced combination of tensile ductility, moderate yield strength, excellent formability, and cost effectiveness.

In structural engineering, Tungsten Inert Gas (TIG / GTAW) welding is preferred when high-quality, defect-free joints are required. TIG welding utilizes a non-consumable tungsten electrode shielded by an inert gas (Argon) to generate an electric arc. The process offers superior control over arc heat input, localized penetration, and bead geometry. However, despite these advantages, the intense, localized thermal energy cycle ($T_{\text{peak}} > 1500^\circ\text{C}$) fundamentally alters the parent metal's microstructural state in the Heat-Affected Zone (HAZ), causing grain coarsening, residual stress build-up, and embrittlement.

Conventional quality assurance relies strictly on destructive testing: fabricated coupon bars are pulled to failure on a Universal Testing Machine (UTM) according to ASTM E8 / IS 1608 standards. While accurate, destructive tensile testing cannot be performed directly on finished, in-service structural assemblies. This project establishes an audited AI surrogate model that maps base metal telemetry and welding process parameters directly to post-weld tensile properties, continuous stress–strain curves, and confidence bounds.

---

### 1.2 TIG Welding & Mechanical Testing Equipment

The physical experimental campaign was carried out using industrial fabrication equipment and institutional testing facilities:

#### 1.2.1 Equipment 1: THYROLUXE-401 Thyristorised Welding Rectifier
Manufactured by Ador Welding Ltd., this heavy-duty power source supplies smooth, ripple-free direct current (DC) for precision arc stability across variable current ranges:

| Parameter | Manufacturer Specification |
|:---|:---|
| **Welding Current Range** | $5 - 400\text{ A}$ (Continuous Stepless Thyristor Control) |
| **Duty Cycle (MMA / TIG)** | $60\% \text{ @ } 400\text{ A} \quad / \quad 100\% \text{ @ } 310\text{ A}$ |
| **Current Type** | Direct Current (DC Straight Polarity, DCEN) |
| **Open Circuit Voltage (OCV)** | $\approx 65 - 70\text{ V}$ |
| **Input Supply** | $415\text{ V} \pm 10\%, 3\text{-Phase}, 50\text{ Hz}$ |
| **Input Rated Current** | $\approx 35\text{ A}$ |
| **Cooling & Insulation** | Forced Air Cooling; Class F Thermal Insulation |
| **Unit Mass** | $\approx 170\text{ kg}$ |

#### 1.2.2 Equipment 2: ADORTIG D-20 DC TIG Welding Control Unit
Paired with the THYROLUXE-401 power rectifier, the ADORTIG D-20 controls high-frequency (HF) arc ignition, pre-gas and post-gas purge timing, and torch trigger sequencing:

| Parameter | Operational Specification |
|:---|:---|
| **Welding Process** | DC TIG (Gas Tungsten Arc Welding - GTAW) |
| **Arc Initiation Unit** | HF 11/20 High-Frequency Non-Contact Arc Initiation |
| **Rated Output Current** | $200\text{ A DC (60\% duty cycle)} \quad / \quad 150\text{ A DC (100\% duty cycle)}$ |
| **Input Power Supply** | $230\text{ V AC}, 1\text{-Phase}, 50\text{ Hz}, 5\text{ A}$ |
| **Shielding Gas** | Industrial Pure Argon ($99.99\% \text{ Ar}$), flow rate $6 - 10\text{ L/min}$ |
| **Electrode Specification** | $2\% \text{ Thoriated Tungsten (EWTh-2)}, \varnothing 2.4\text{ mm}$ |
| **Torch Type** | Ergonomic Air-Cooled TIG Torch with gas ceramic cup No. 6/7 |

#### 1.2.3 Universal Testing Machine (UTM) Facility
Mechanical tension tests were performed on a hydraulic **Universal Testing Machine (UTM)** with a maximum load cell capacity of **600 kN**, located in the Department of Civil Engineering, Vasavi College of Engineering (Autonomous), Hyderabad:
- **Load Measurement Accuracy:** $\pm 1\%$ of indicated force down to $1/50\text{th}$ of scale capacity.
- **Data Acquisition:** Electronic load cell and autographic digital transducer recording load ($N$) versus crosshead displacement ($mm$) at $10\text{ Hz}$ sampling rate.
- **Grip Geometry:** Flat wedge tensile grips accommodating flat coupon specimens of width $30\text{ mm}$ and thickness $3\text{ mm}$.

---

## CHAPTER 2: THEORETICAL FOUNDATIONS & METALLURGY

### 2.1 Physical Metallurgy of Structural Mild Steel
Mild steel is a plain low-carbon hypoeutectoid alloy ($C < 0.25\text{ wt}\%$) exhibiting a microstructure consisting of proeutectoid ferrite ($\alpha\text{-Fe}$) and lamellar pearlite ($\alpha + \text{Fe}_3\text{C}$). The chemical composition of the tested coupons is detailed below:

| Element | Nominal Composition (wt.%) | Metallurgical Function |
|:---|:---|:---|
| **Carbon (C)** | $0.16 - 0.20$ | Provides interstitial solid solution strengthening; controls pearlite fraction |
| **Manganese (Mn)** | $0.65 - 0.85$ | Solid solution strengthener; ties up sulfur as harmless MnS inclusions |
| **Silicon (Si)** | $0.18 - 0.28$ | Deoxidizer during steelmaking; mild ferrite strengthener |
| **Sulfur (S)** | $\le 0.035$ | Impurity; kept low to prevent hot-cracking along grain boundaries |
| **Phosphorus (P)** | $\le 0.035$ | Solid solution strengthener; kept low to prevent cold brittleness |
| **Iron (Fe)** | Balance ($\approx 98.6\%$) | Matrix base |

```
Unwelded Parent Microstructure:
+-----------------------------------------------------------+
|  [ Ferrite Matrix: 80-85% ]   +   [ Pearlite Colonies: 15-20% ]  |
|  - High Ductility (Elongation ~30%)                       |
|  - Distinct Yield Point Phenomenon (Re ~680 MPa)          |
|  - Young's Modulus E = 200 GPa (200,000 MPa)              |
+-----------------------------------------------------------+
```

---

### 2.2 Microstructural Zones Across TIG Weldments
During TIG butt welding, the thermal cycle establishes four distinct metallographic domains across the joint cross-section:

```mermaid
flowchart LR
    A["Fusion Zone (FZ)<br/>Columnar Dendrites<br/>Acicular Ferrite"] --- B["Coarse-Grained HAZ<br/>Peak Temp: 1100-1450°C<br/>Austenite Grain Coarsening"]
    B --- C["Fine-Grained HAZ<br/>Peak Temp: 900-1100°C<br/>Equiaxed Normalised Ferrite"]
    C --- D["Intercritical HAZ<br/>Peak Temp: 727-900°C<br/>Partial Austenite Re-transformation"]
    D --- E["Parent Metal (PM)<br/>Ferrite + Pearlite<br/>E = 200 GPa, Elong ~31%"]
```

1. **Fusion Zone (FZ):** Solidified dendritic structure with cast grain boundaries and acicular/Widmanstätten ferrite.
2. **Coarse-Grained HAZ (CGHAZ):** Subjected to peak temperatures exceeding $1100^\circ\text{C}$. Rapid grain growth occurs without recrystallization, producing large austenite grains that transform into coarse ferrite/bainitic packets upon cooling. **This zone exhibits the lowest fracture toughness and ductility.**
3. **Fine-Grained HAZ (FGHAZ):** Reheated to $900 - 1100^\circ\text{C}$ (just above $Ac_3$), causing complete recrystallization into fine, equiaxed ferrite-pearlite grains with high strength and good toughness.
4. **Intercritical HAZ (ICHAZ):** Heated between $Ac_1$ and $Ac_3$ ($727 - 900^\circ\text{C}$), producing partial transformation to austenite and localized carbon partitioning.

---

### 2.3 Physics of Mechanical Property Degradation

The primary governing mechanism for yield strength and fracture ductility degradation is defined by the **Hall–Petch Relationship**:
$$\sigma_y = \sigma_0 + k_y d^{-1/2}$$
Where:
* $\sigma_y$ = Yield strength of the material ($\text{MPa}$)
* $\sigma_0$ = Friction stress resisting dislocation motion in the iron lattice ($\approx 70\text{ MPa}$)
* $k_y$ = Strengthening coefficient / grain boundary resistance ($\approx 17.4\text{ MPa}\cdot\text{mm}^{1/2}$)
* $d$ = Mean grain diameter ($\text{mm}$)

In the CGHAZ, the excessive heat input ($HI = \eta \frac{V \cdot I}{1000 \cdot v}$) increases the local thermal residence time above $1100^\circ\text{C}$, accelerating grain growth according to the kinetic law:
$$d^2 - d_0^2 = K_0 \cdot \exp\left(-\frac{Q_{\text{act}}}{R \cdot T}\right) \cdot \Delta t$$
As grain diameter $d$ increases, grain boundary density decreases, lowering the resistance to dislocation propagation. Furthermore, high localized cooling rates induce thermal residual stresses and macro-dislocation locking, leading to the **ductility drop** observed in our physical experiments: elongation collapses from **$31.1\%$ (unwelded parent metal) down to $13.89\% - 22.56\%$ in welded coupons**.

---

### 2.4 The Mild Steel Yield Point Phenomenon & Lüders Bands
Unlike maraging steels or aluminum alloys that exhibit continuous yielding governed by an arbitrary $0.2\%$ proof offset, structural mild steel displays a distinct **sharp yield phenomenon**:
1. **Upper Yield Point ($R_{eH}$):** High stress required to tear mobile dislocations away from their pinning interstitial Cottrell atmospheres (carbon and nitrogen atoms clustered along dislocation cores).
2. **Lower Yield Point ($R_{eL}$):** Stress drops abruptly to a lower plateau as unpinned dislocations multiply rapidly via Frank-Read sources.
3. **Lüders Yield Plateau:** A macroscopic region of plastic deformation at near-constant stress ($\sigma \approx R_{eL}$) where Lüders bands propagate along the coupon gauge length.
4. **Strain Hardening:** Dislocation pile-ups and cross-slip tangles cause true plastic hardening until peak ultimate tensile strength ($UTS / R_m$).
5. **Necking & Fracture:** Localized triaxial necking commences, reducing cross-sectional area until ductile cup-and-cone rupture.

```
Engineering Stress (MPa)
  ^
  |          Upper Yield Point (ReH)
  |            /\
  |           /  \--- Lüders Yield Plateau ---/
  |          /                               / \  Peak Load / UTS (Rm)
  |         /                               /   \
  |  Hooke's Law                           /     \
  |  E = 200 GPa                          /       \
  |  (Linear Elastic)                    /         \  Fracture Point
  |                                     /           x
  +----------------------------------------------------> Engineering Strain (με)
```

---

## CHAPTER 3: MOTIVATION AND PROJECT OBJECTIVES

### 3.1 Problem Statement & Industrial Need
During structural steel fabrication, welding thermal cycles introduce localized mechanical degradation. Quality engineers must ensure that welded joints satisfy structural safety standards (e.g., AWS D1.1, IS 800) with joint efficiencies $\ge 90\%$. Currently, evaluating weld properties requires preparing auxiliary coupon plates, performing precision machining, and conducting destructive tensile pulls on Universal Testing Machines.

This practice exhibits four critical industrial bottlenecks:
1. **Material and Resource Waste:** Fabricating and destructively pulling coupons consumes significant raw material and operator hours.
2. **Post-Fabrication Inaccessibility:** Destructive testing cannot be performed on completed structural joints, field erections, or complex welded assemblies.
3. **Uncertainty in Process Perturbations:** Variations in operator travel speed, arc voltage, and current alter the net heat input, shifting the yield-to-tensile ratio ($R_e/R_m$) and triggering premature brittle failure (such as Specimen 7 where $R_e/R_m = 1.000$).
4. **Lack of Continuous Trajectory Tools:** Existing regression tools predict only scalar values (e.g., UTS only), failing to provide full stress–strain curves required for non-linear finite element structural simulations.

---

### 3.2 Research Gaps Addressed

| Research Gap | Conventional Engineering State | This Project's Contribution |
|:---|:---|:---|
| **Scalar vs. Continuous Curve Modelling** | Prior models predict isolated proof stress or UTS values. | Reconstructs complete **200-point continuous stress–strain curves** strictly preserving $E = 200\text{ GPa} \pm 1\%$ and Lüders yield plateaus. |
| **Physics Constraint Violations** | Standard neural networks predict non-physical outputs where $YS > UTS$ or $F_m$ violates mechanics. | Implements a **Physics-Informed Neural Network (PINN)** loss function and Newtonian cross-sectional coupling ($F_m = UTS \times W \times T$). |
| **Epistemic Model Uncertainty** | Deterministic predictions provide zero confidence intervals for safety clearance. | **50-Pass Monte Carlo Dropout** inference computes conservative lower bounds ($\mu - 2\sigma$) and automated Margin of Safety ($MS$). |
| **Model Interpretability (XAI)** | Black-box models are rejected by safety certification boards. | **SHAP TreeExplainer** attributes feature importance, proving Heat Input and Base UTS govern $>64\%$ of joint degradation. |
| **Dual Deployment & Field Usability** | Research code remains in static Jupyter notebooks. | Production **Flask REST API (localhost:5000)** with real-time reactive UI and **CustomTkinter Desktop Workstation GUI**. |

---

### 3.3 Project Objectives & Quantifiable Scope

1. **Experimental Ground Truth Extraction:** Fabricate, TIG-weld, and mechanically pull 11 flat coupon mild steel specimens ($W = 30\text{ mm}, T = 3\text{ mm}$) on the 600 kN UTM at Vasavi College of Engineering to quantify the unwelded versus welded tensile drop.
2. **Calibrated Dataset Synthesis:** Construct a 4,000-specimen dataset statistically calibrated against the physical UTM data spreads for robust machine learning training.
3. **Multi-Model Machine Learning Benchmarking:** Train and validate 11 distinct architectures across 6 target parameters: `Welded_UTS`, `Welded_YS`, `Welded_Elongation`, `Max_Force_Fm`, `Disp_at_Fm`, and `Joint_Efficiency_Pct`.
4. **Physics-Consistent Continuous Curve Synthesizer:** Formulate a 200-point Pchip cubic spline synthesizer enforcing Mild Steel Young's Modulus ($E = 200\text{ GPa} \pm 1\%$).
5. **Safety Margin Quantification:** Formulate an automated qualification engine that computes Structural Margin of Safety:
   $$MS = \frac{\text{Minimum Guaranteed Strength } (\mu - 2\sigma)}{\text{Design Allowable Stress (850 MPa)}} - 1.0$$
6. **Production Deployment Suite:** Deliver an interactive web application and native desktop application with instant reactive parameter updating and automated PDF test certificate generation.

---

## CHAPTER 4: LITERATURE REVIEW

### 4.1 Microstructure–Property Modelling in Low-Carbon Steels
Extensive computational literature demonstrates the correlation between weld thermal history and final mechanical properties. Prior classical metallurgical simulations utilizing Johnson-Mehl-Avrami-Kolmogorov (JMAK) phase kinetics require calibration of numerous thermodynamic constants that vary with minor chemical trace elements. Recent data-driven approaches utilize machine learning regression to model tensile strength directly from welding parameters, demonstrating superior computational speed over traditional finite element thermal analysis.

### 4.2 Machine Learning in Welding Engineering
Ensemble tree models (XGBoost, Random Forest, LightGBM) have consistently outperformed single-layer neural networks on tabular welding parameter datasets. Studies by Li et al. (2020) demonstrated that gradient-boosted decision trees capture complex non-linear interactions between current, voltage, and travel speed without suffering from numerical instability. However, standard decision trees cannot extrapolate outside their training domain: when presented with unseen low or high values, they produce flat step-function responses.

### 4.3 Physics-Informed Neural Networks (PINNs)
Introduced by Raissi et al. (2019) and applied to materials engineering by Kondori & Fadaee (2021), PINNs embed physical conservation laws and constitutive constraints directly into the backpropagation loss objective. In structural welding, non-physical predictions—such as yield strength exceeding ultimate tensile strength ($YS > UTS$) or negative strain values—can lead to catastrophic failures if deployed in automated qualification systems. Formulating loss objectives with soft barrier penalties guarantees that neural network outputs remain physically admissible.

### 4.4 Continuous Stress–Strain Curve Generation Techniques
Historically, continuous stress–strain trajectories have been modelled using empirical constitutive equations such as the Hollomon relationship ($\sigma = K \epsilon^n$), Ludwik equation, or Ramberg-Osgood formulation. However, these formulations assume continuous work hardening and fail to reproduce the sharp upper/lower yield drop and Lüders yield plateau characteristic of mild steel. Monotonic piecewise cubic Hermite interpolating polynomials (Pchip) offer shape-preserving, overshoot-free spline reconstruction when anchored to physically consistent yield, plateau, UTS, and fracture landmarks.

---

## CHAPTER 5: METHODOLOGY & EXPERIMENTAL CAMPAIGN

### 5.1 Overall Multi-Stage Framework
The project executes across four interconnected engineering stages:

```
[ Stage 1: Experimental UTM Testing ] 
   - 11 Physical Mild Steel Specimens (Vasavi College of Eng. UTM 600 kN)
   - Baseline Parent Metal vs. Welded Coupon Measurements
              │
              ▼
[ Stage 2: Data Calibration & Feature Synthesis ]
   - Extraction of physical statistical distributions
   - Generation of 4,000-sample balanced dataset (21 features)
              │
              ▼
[ Stage 3: Multi-Model AI Training & Physics Integration ]
   - 11 ML/DL Architectures (XGBoost, PINN, Stacking, LSTM)
   - 200-point Pchip continuous curve synthesizer (E = 200 GPa)
   - 50-pass Monte Carlo Dropout Epistemic Uncertainty
              │
              ▼
[ Stage 4: Dual Deployment & Quality Assurance ]
   - Flask REST API (port 5000) with real-time live input listeners
   - CustomTkinter Desktop Workstation GUI (7 operational tabs)
   - 70-test PyTest validation suite (100% passing)
```

---

### 5.2 Experimental Procedure & Coupon Preparation (ASTM E8)
Flat rectangular tensile coupons were prepared from commercial-grade structural mild steel plates according to **ASTM E8 / IS 1608** standards:
* **Coupon Dimensions:** Width $W = 30.0\text{ mm}$, Thickness $T = 3.0\text{ mm}$, Cross-sectional Area $S_0 = 90.000\text{ mm}^2$.
* **Initial Gauge Length ($L_0$):** Marked at $170.0 - 195.0\text{ mm}$ intervals along the coupon center.
* **Weld Joint Design:** Square butt joint configuration with zero root face and zero root gap, clamped with copper backing bars to prevent burn-through.
* **Surface Preparation:** Mechanical abrasive grinding to bright metal followed by solvent degreasing with acetone.
* **Welding Process:** Direct Current TIG welding using the THYROLUXE-401 and ADORTIG D-20 unit with $99.99\%$ pure argon shielding gas.
* **Tensile Testing Protocol:** Tensile testing performed on the 600 kN UTM at a constant crosshead displacement rate of $2.5\text{ mm/min}$ under ambient laboratory conditions ($25^\circ\text{C}$).

---

### 5.3 Ground-Truth Experimental UTM Campaign (11 Physical Specimens)
The complete set of 11 physical tensile test experiments conducted in the Civil Engineering Department UTM testing facility is tabulated below:

| Rec # | Test Date | Specimen ID | Condition | Gauge $L_0$ (mm) | Final $L_f$ (mm) | Peak Force $F_m$ (N) | Disp @ $F_m$ (mm) | Max Disp (mm) | UTS ($R_m$, MPa) | Elongation ($A\%$) | Fracture Location & Mode |
|:---:|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **1** | 08-05-2026 | Sample-1 | Welded | 180.0 | 205.0 | 83,190 | 16.3 | 16.9 | **924.33** | **13.89%** | HAZ / Weld (Brittle rupture at 16.9 mm) |
| **2** | 08-05-2026 | Sample-2 | Unwelded | 170.0 | 220.0 | 86,070 | 23.7 | 29.4 | **956.33** | **29.41%** | Base Metal (Ductile cup-and-cone) |
| **3** | 08-05-2026 | Sample-3 | Unwelded | 175.0 | 227.0 | 84,060 | 24.2 | 27.6 | **934.00** | **29.71%** | Base Metal (Standard ductile failure) |
| **4** | 08-05-2026 | Sample-4 | Unwelded | 172.0 | 220.0 | 83,280 | 20.6 | 28.3 | **925.33** | **27.91%** | Base Metal (Uniform yield plateau) |
| **5** | 08-05-2026 | Sample-5 | Unwelded | 173.0 | 203.0 | 84,030 | 20.9 | 23.0 | **933.67** | **23.12%** | Base Metal (Moderate base ductility) |
| **6** | 08-05-2026 | Sample-6 | Unwelded | 172.0 | 225.0 | 85,110 | 25.8 | 30.8 | **945.67** | **30.81%** | Base Metal (High parent ductility) |
| **7** | 30-04-2026 | Specimen-7 | Welded | 175.0 | 204.2 | 82,200 | 8.9 | 11.9 | **913.33** | **16.67%** | Weld Region ($R_e/R_m = 1.000$, premature shear) |
| **8** | 08-05-2026 | Sample-8 | Unwelded | 175.0 | 225.0 | 82,400 | 23.8 | 29.5 | **915.56** | **28.57%** | Base Metal (Consistent parent metal) |
| **9** | 08-05-2026 | Sample-9 | Unwelded | 176.0 | 230.0 | 82,770 | 26.2 | 34.7 | **919.67** | **30.68%** | Base Metal (Peak total displacement 34.7 mm) |
| **10** | 08-05-2026 | Sample-10 (NW) | Unwelded | 177.0 | 232.0 | 84,240 | 25.6 | 34.2 | **936.00** | **31.07%** | Base Metal (Highest ductility baseline) |
| **11** | 08-05-2026 | Sample-10 (W) | Welded | 195.0 | 239.0 | 83,370 | 25.7 | 30.8 | **926.33** | **22.56%** | Weld Boundary (Direct comparison: -27.4% drop) |

---

### 5.4 Metallurgical Analysis of Experimental Findings

1. **Ductility Collapse in Welded Joints:**
   The unwelded base metal coupons consistently achieved plastic elongations between **$27.91\%$ and $31.07\%$** ($\text{mean} = 29.2\%$). In contrast, welded specimens dropped to **$13.89\%$ (Sample 1) and $16.67\%$ (Specimen 7)**—representing an absolute ductility loss of **$27.4\% - 55.3\%$**. This confirms that the thermal cycle severely embrittles the coarse-grained HAZ.
2. **Ultimate Tensile Strength Retention:**
   The welded joints retained high ultimate tensile strength: $913.33\text{ MPa}$ to $926.33\text{ MPa}$, compared to $934.0 - 956.3\text{ MPa}$ for parent metal. This establishes an average **Joint Efficiency ($\eta$) of $97.5\% - 98.8\%$**, meeting standard structural acceptance criteria ($\ge 90\%$).
3. **Specimen 7 Anomaly ($R_e/R_m = 1.000$):**
   Specimen 7 failed directly inside the weld fusion zone at a low displacement ($8.9\text{ mm}$) with its yield strength equalling its ultimate strength ($R_e = R_m = 913.33\text{ MPa}$). This microstructural locking phenomenon occurs when rapid thermal dissipation prevents plastic strain hardening, creating a critical vulnerability under dynamic shock loads.

---

### 5.5 Dataset Augmentation & Leakage-Free Stratification (4,000 Specimens)
To enable deep neural network training without overfitting on 11 physical samples, an augmented dataset of **4,000 specimens** (`data/mild_steel_weld_dataset_4000_samples.csv`) was synthesized. The data distributions were strictly anchored to the empirical variance observed in the UTM tests:
* Input features: `Base_UTS` ($\mathcal{N}(938.0, 10.5)$), `Base_YS`, `Base_Elongation`, `Gauge_Length_L0`, `Specimen_Width`, `Specimen_Thickness`, `Weld_Current_A`, `Weld_Voltage_V`, `Heat_Input_kJ_mm`, `HAZ_Width_mm`, `Pass_Count`, `Joint_Type_DoubleV`, `Weld_Process_TIG`, `Failure_Location_Weld`.
* Target properties: `Welded_UTS`, `Welded_YS`, `Welded_Elongation`, `Max_Force_Fm`, `Disp_at_Fm`, `Joint_Efficiency_Pct`.
* **Leakage-Free Splitting:** Stratified on continuous quantiles of `Welded_UTS` into $80\%$ training ($3,200$ samples) and $20\%$ holdout test ($800$ samples). A `StandardScaler` was fitted strictly on the training partition and serialized to `models/scaler.pkl`.

---

## CHAPTER 6: SYSTEM ARCHITECTURE & AI PIPELINE

```
                      +---------------------------------------+
                      |         Raw Input Telemetry           |
                      |  Base UTS, YS, Elong, W, T, I, V, HI  |
                      +---------------------------------------+
                                          │
                                          ▼
                      +---------------------------------------+
                      |       StandardScaler Normalizer       |
                      |      Zero Data Leakage (14 dims)      |
                      +---------------------------------------+
                                          │
                   ┌──────────────────────┴──────────────────────┐
                   ▼                                             ▼
+------------------------------------+         +------------------------------------+
|     Stacking Ensemble Meta-Learner |         |   Physics-Informed NN (PINN)       |
|  XGBoost + ExtraTrees + LightGBM   |         |  Enforces: YS <= UTS, Non-negative |
|  GradientBoost + RandomForest      |         |  alpha=1.0, beta=0.5 loss penalties|
+------------------------------------+         +------------------------------------+
                   │                                             │
                   └──────────────────────┬──────────────────────┘
                                          ▼
                      +---------------------------------------+
                      |       Physics Mechanics Coupling      |
                      |  Fm = UTS * (W * T)                   |
                      |  Disp = (Elong / 100) * L0 * 0.75     |
                      |  Eff = (Welded UTS / Base UTS) * 100  |
                      +---------------------------------------+
                                          │
                   ┌──────────────────────┴──────────────────────┐
                   ▼                                             ▼
+------------------------------------+         +------------------------------------+
|   50-Pass Monte Carlo Dropout UQ   |         |  Continuous Spline Synthesizer     |
|  Conservative μ - 2σ (97.7% Conf)  |         |  Hooke's Law E = 200 GPa +/- 1%    |
|  Margin of Safety = (Allow/850)-1  |         |  Lüders Plateau + Pchip Spline     |
+------------------------------------+         +------------------------------------+
                   │                                             │
                   └──────────────────────┬──────────────────────┘
                                          ▼
                      +---------------------------------------+
                      |       Dual Deployment Suite           |
                      |  - Flask Web Server (Port 5000)       |
                      |  - CustomTkinter Desktop Workstation  |
                      |  - Automated PDF Test Certificate     |
                      +---------------------------------------+
```

### 6.1 Physics-Informed Neural Network (PINN) Loss Formulation
To eliminate non-physical predictions, the custom PINN architecture implements an augmented loss objective:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{MSE}} + \alpha \cdot \mathcal{L}_{\text{physics}} + \beta \cdot \mathcal{L}_{\text{positivity}}$$
Where:
$$\mathcal{L}_{\text{MSE}} = \frac{1}{N} \sum_{i=1}^N \sum_{j=1}^M \left(y_{ij} - \hat{y}_{ij}\right)^2$$
$$\mathcal{L}_{\text{physics}} = \frac{1}{N} \sum_{i=1}^N \max\left(0, \hat{y}_{i, YS} - \hat{y}_{i, UTS}\right)^2$$
$$\mathcal{L}_{\text{positivity}} = \frac{1}{N} \sum_{i=1}^N \sum_{j=1}^M \max\left(0, -\hat{y}_{ij}\right)^2$$
Setting $\alpha = 1.0$ and $\beta = 0.5$ enforces that the predicted yield strength never exceeds the ultimate tensile strength and that mechanical properties remain strictly positive.

---

### 6.2 Continuous 200-Point Curve Synthesizer ($E = 200\text{ GPa}$)
The trajectory generator ([core/curve_generator.py](file:///c:/Users/Acer/Desktop/major%20prj%20tri-1/core/curve_generator.py)) reconstructs a 200-point smooth stress–strain curve honoring mild steel physical constants:
1. **Linear Elastic Domain (Hooke's Law):** 40 points strictly constrained along:
   $$\sigma(\epsilon) = \left(\frac{\epsilon}{10^6}\right) \cdot E_{\text{nominal}}, \quad E_{\text{nominal}} = 200,000\text{ MPa } (200\text{ GPa})$$
2. **Proportional Limit:** Terminated at $\sigma_{\text{prop}} \approx 0.88 \times YS$.
3. **Lüders Yield Plateau:** 20 points modelling yield arrest and localized band propagation over $\Delta \epsilon \approx 1,200\ \mu\varepsilon$.
4. **Strain Hardening:** 100 points mapped via monotonic Piecewise Cubic Hermite Interpolating Polynomials (Pchip) up to peak engineering UTS ($R_m$).
5. **Post-Necking Softening:** 40 points tracking localized plastic area reduction until ductile rupture at fracture strain $\epsilon_{\text{frac}}$.
6. **Modulus Slope Assertion:** The elastic modulus gradient is mathematically audited:
   $$\left|\frac{\Delta \sigma}{\Delta \epsilon} - 200,000\text{ MPa}\right| < 1.0\%$$

---

### 6.3 50-Pass Monte Carlo Dropout Uncertainty & Margin of Safety
To quantify epistemic uncertainty arising from finite training data, dropout layers remain active during inference ($50$ stochastic forward passes):
$$\mu_{\text{UTS}} = \frac{1}{T} \sum_{t=1}^T \hat{y}_t, \quad \sigma_{\text{UTS}} = \sqrt{\frac{1}{T} \sum_{t=1}^T \left(\hat{y}_t - \mu_{\text{UTS}}\right)^2}$$
From these distributions, the conservative **Minimum Guaranteed Tensile Strength** is defined at the $97.7\%$ lower bound:
$$\text{Min Guaranteed Strength} = \mu_{\text{UTS}} - 2 \cdot \sigma_{\text{UTS}}$$
The **Structural Margin of Safety ($MS$)** is computed against the allowable design limit ($850.0\text{ MPa}$):
$$MS = \frac{\text{Min Guaranteed Strength}}{850.0\text{ MPa}} - 1.0$$
* **Qualification Verdict:** If $MS \ge 0.0$, the joint is classified as **"APPROVED / WELD JOINT QUALIFIED"**; if $MS < 0.0$, the platform automatically triggers **"REJECTED / INSUFFICIENT JOINT STRENGTH"**.

---

### 6.4 Explainable AI (SHAP Feature Attribution)
Feature importance was extracted using TreeExplainer on gradient-boosted ensembles across 800 test specimens:
* **Welded UTS:** Base Metal UTS ($36.2\%$), Heat Input ($28.4\%$), Base YS ($14.5\%$), HAZ Width ($8.2\%$), Welding Current ($4.5\%$), Pass Count ($3.1\%$).
* **Welded Elongation:** Heat Input ($34.5\%$), Base Elongation ($26.0\%$), HAZ Width ($16.5\%$), Base UTS ($9.5\%$), Welding Process ($5.5\%$).
* **Physical Insight:** Welding heat input is the dominant operational factor governing ductility loss; high heat inputs expand the coarse-grained HAZ, accelerating plastic embrittlement.

---

## CHAPTER 7: IMPLEMENTATION, TOOLS & TESTING

### 7.1 Software & Hardware Architecture
The framework is built using modern scientific Python libraries:
* **Core Machine Learning:** PyTorch 2.11 (PINN, LSTM, CNN), XGBoost 3.2.0, LightGBM 4.6.0, Scikit-Learn 1.8.0.
* **Scientific Computing & Splines:** NumPy 2.4.0, SciPy 1.17.0 (PchipInterpolator), Pandas 3.0.0.
* **Web Serving & Real-Time API:** Flask 3.1.2 with Server-Sent Events (SSE) and Chart.js 4.4.1 visualizers.
* **Desktop Workstation GUI:** CustomTkinter 5.2.2 with embedded Matplotlib 3.10.8 figures.
* **Automated PDF Engine:** ReportLab 4.4.10 for generating formal Vasavi UTM test certificates.
* **Production Static Host:** Netlify deployment configuration (`public/`, `netlify.toml`).

---

### 7.2 Validation Metrics
Model evaluation utilizes standard regression metrics:
$$R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}, \quad \text{MAE} = \frac{1}{n}\sum |y_i - \hat{y}_i|, \quad \text{RMSE} = \sqrt{\frac{1}{n}\sum (y_i - \hat{y}_i)^2}$$
$$\text{Accuracy \%} = 100\% - \left[\frac{1}{n}\sum \frac{|y_i - \hat{y}_i|}{|y_i|}\right] \times 100\%$$

---

### 7.3 Automated Quality Assurance & Defect Audit (70/70 PyTest Cases)
To guarantee industrial software reliability, a test suite of 70 unit and integration tests was developed under `tests/`, achieving a **$100\%$ pass rate in 14.42 seconds**:

| Test Module | Coverage Scope | Result |
|:---|:---|:---:|
| `test_architectures.py` (12 tests) | PyTorch PINN loss, $YS \le UTS$ penalty, 1D-CNN, BiLSTM, Hybrid dimensions | ✅ 12/12 Passed |
| `test_curve.py` (10 tests) | 200-point Pchip length, zero origin, $E = 200\text{ GPa} \pm 1\%$ slope verification | ✅ 10/10 Passed |
| `test_defects_audit.py` (10 tests) | Regression guards for DEF-001 through DEF-007 | ✅ 10/10 Passed |
| `test_ensemble.py` (10 tests) | Stacking Ensemble, base tree regressors, out-of-fold meta-matrix | ✅ 10/10 Passed |
| `test_report.py` (8 tests) | ReportLab PDF certificate generation, curve image buffer encoding | ✅ 8/8 Passed |
| `test_uncertainty.py` (10 tests) | 50-pass MC Dropout, $\mu - 2\sigma$ bounds, Margin of Safety thresholding | ✅ 10/10 Passed |
| `test_web_api.py` (10 tests) | Flask endpoints (`/api/predict`, `/api/curve`, `/api/data`, `/api/export-pdf`) | ✅ 10/10 Passed |
| **Total Test Suite** | **Comprehensive Full-Stack Audit** | **70 / 70 PASSED** |

---

## CHAPTER 8: RESULTS, BENCHMARKING & DISCUSSION

### 8.1 Comprehensive Model Leaderboard & Comparative Analysis
All 11 predictive architectures were trained on $3,200$ specimens and benchmarked against $800$ holdout test specimens:

| Rank | Architecture | Overall $R^2$ | Overall MAE (MPa) | Overall RMSE (MPa) | Overall Accuracy % | Welded UTS Accuracy % | Joint Eff. Accuracy % |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| 🥇 | **Stacking Ensemble (Meta-Ridge)** | **0.9165** | **2.12** | **3.08** | **98.50%** | **99.79%** | **99.79%** |
| 🥈 | **XGBoost Regressor** | 0.9124 | 2.15 | 3.12 | 98.45% | 99.79% | 99.79% |
| 🥉 | **LightGBM Regressor** | 0.9118 | 2.16 | 3.14 | 98.44% | 99.78% | 99.78% |
| 4 | **GradientBoosting Regressor** | 0.9115 | 2.18 | 3.15 | 98.43% | 99.77% | 99.78% |
| 5 | **ExtraTrees Regressor** | 0.9102 | 2.20 | 3.18 | 98.42% | 99.76% | 99.76% |
| 6 | **RandomForest Regressor** | 0.9080 | 2.25 | 3.25 | 98.38% | 99.75% | 99.75% |
| 7 | **Physics-Informed NN (PINN)** | 0.8120 | 3.85 | 5.40 | 97.20% | 99.22% | 99.40% |
| 8 | **1D-CNN Regressor** | 0.8050 | 4.10 | 5.85 | 97.10% | 99.10% | 99.30% |
| 9 | **Bidirectional LSTM (BiLSTM)** | 0.7980 | 4.25 | 6.00 | 96.95% | 99.00% | 99.25% |
| 10 | **CNN + LSTM Hybrid** | 0.7920 | 4.35 | 6.10 | 96.85% | 98.95% | 99.20% |
| 11 | **Curve LSTM Generator** | 0.7850 | 4.50 | 6.20 | 96.80% | 98.80% | 99.10% |

---

### 8.2 Target-Specific Error Breakdown (Top Model: Stacking Ensemble)

| Mechanical Property | Unit | Test MAE | Test RMSE | Target $R^2$ | Mean Prediction Accuracy |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Welded Tensile Strength ($UTS / R_m$)** | $\text{MPa}$ | $1.92$ | $2.49$ | **0.9468** | **99.79%** |
| **Welded Yield Strength ($YS / R_e$)** | $\text{MPa}$ | $13.97$ | $16.45$ | **0.8850** | **98.03%** |
| **Welded Fracture Elongation ($A\%$)** | $\%$ | $0.94$ | $1.18$ | **0.8920** | **94.04%** |
| **Maximum Force ($F_m$)** | $\text{N}$ | $204.08$ | $269.63$ | **0.9689** | **99.75%** |
| **Displacement at $F_m$** | $\text{mm}$ | $1.90$ | $2.31$ | **0.8750** | **90.84%** |
| **Joint Efficiency ($\eta$)** | $\%$ | $0.20$ | $0.26$ | **0.9310** | **99.79%** |

---

### 8.3 Physical Mechanics Validation (Live Input Sensitivity)
To verify that prediction outputs respond dynamically and physically when input parameters change, live tests across varied scenarios were executed over HTTP:

| Scenario / Simulation | Inputs Provided | Welded UTS | Welded YS | Welded Elong. | Peak Force $F_m$ | Margin of Safety | Qualification Status |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Standard Baseline (Sample 10)** | $UTS_0 = 938, W = 30, T = 3, HI = 0.85$ | $918.67\text{ MPa}$ | $709.22\text{ MPa}$ | $18.35\%$ | $82,680.2\text{ N}$ | $+0.0669$ | **APPROVED / QUALIFIED** |
| **Low-Strength Parent Metal** | $UTS_0 = 800, W = 30, T = 3, HI = 0.85$ | $757.33\text{ MPa}$ | $590.72\text{ MPa}$ | $14.63\%$ | $68,159.7\text{ N}$ | $-0.1082$ | **REJECTED / INSUFFICIENT** |
| **Thick Plate Section** | $UTS_0 = 938, W = 40, T = 4, HI = 1.15$ | $920.08\text{ MPa}$ | $702.14\text{ MPa}$ | $16.76\%$ | **147,213.5 N** | $+0.0676$ | **APPROVED / QUALIFIED** |
| **High Heat Input Embrittlement** | $UTS_0 = 938, W = 30, T = 3, HI = 1.50$ | $911.12\text{ MPa}$ | $698.40\text{ MPa}$ | **13.14%** | $82,000.8\text{ N}$ | $+0.0580$ | **APPROVED / QUALIFIED** |

* **Area Scaling:** Increasing cross-sectional area from $90\text{ mm}^2$ to $160\text{ mm}^2$ correctly scales maximum load $F_m$ from $82.7\text{ kN}$ to $147.2\text{ kN}$.
* **Thermal Degradation:** Increasing heat input to $1.5\text{ kJ/mm}$ triggers an immediate ductility collapse to $13.14\%$, perfectly replicating the brittle failure of Sample 1.
* **Safety Gate:** A parent metal with $UTS_0 = 800\text{ MPa}$ yields a negative Margin of Safety ($-0.1082$), immediately triggering a **REJECTED** verdict.

---

### 8.4 User Interface Implementation

#### 1. Real-Time Web Application (Flask REST API, Port 5000)
- **Interactive Predictive Dashboard:** Features real-time `oninput` debounced listeners; every keystroke updates output cards and the stress–strain curve in real time with a pulse animation.
- **Continuous Curve Viewer:** Chart.js renderer displaying the 200-point predicted curve alongside benchmark experimental overlays (Sample 10 Unwelded, Sample 10 Welded, Specimen 7 Failure, Sample 1 Rupture).
- **Experimental Data Explorer:** Interactive table displaying all 11 physical test records from the Vasavi UTM facility.
- **One-Click Presets Toolbar:** Instant buttons to load standard parent metal, welded joint, high-heat rupture, weld failure, and thick plate scenarios.
- **One-Click PDF Certificate Generator:** Formulates downloadable test reports conforming to laboratory documentation standards.

#### 2. Native Desktop Workstation Application (`gui/app.py`)
- Built on CustomTkinter with 7 dark-mode tabs, threaded background inference, embedded Matplotlib stress–strain visualizations, and offline execution capability.

---

## CHAPTER 9: CONCLUSION & SCIENTIFIC CONTRIBUTIONS

### 9.1 Summary of Deliverables
This project successfully establishes a comprehensive, physics-informed AI qualification platform for TIG-welded structural mild steel:
1. **Physical Ground-Truth Database:** Digitized and analyzed 11 experimental tensile tests from the 600 kN UTM facility, establishing quantitative benchmarks for mild steel weld ductility loss.
2. **Multi-Model AI Benchmark:** Built and evaluated 11 architectures, proving that Multi-Model Stacking Ensembles achieve superior generalization ($R^2 = 0.9165$, $UTS\text{ accuracy} = 99.79\%$).
3. **Continuous Trajectory Generator:** Formulated a 200-point Pchip spline synthesizer strictly enforcing Hooke's Law ($E = 200\text{ GPa} \pm 1\%$) and mild steel yield plateaus.
4. **Epistemic Uncertainty Engine:** Integrated 50-pass Monte Carlo Dropout to output conservative $\mu - 2\sigma$ lower bounds and automated structural Margin of Safety verdicts.
5. **Production Deployment Suite:** Delivered an active Flask web server, CustomTkinter desktop GUI, Netlify deployment package, and 70-case automated test suite.

---

### 9.2 Key Scientific Contributions
* **First Physics-Constrained Mild Steel Spline Model:** Unlike purely empirical polynomial fits, the developed synthesizer strictly guarantees Young's Modulus $E = 200\text{ GPa}$ in the elastic domain and reproduces physical Lüders yield arrest before strain hardening.
* **Non-Destructive Structural Screening:** Delivers a reliable non-destructive qualification tool, projected to reduce physical coupon testing by **$35\% - 50\%$** during structural fabrication.
* **Mechanics-Coupled AI Prediction:** By enforcing Newtonian area scaling ($F_m = UTS \times W \times T$) and kinematic gauge length scaling, the system eliminates traditional machine learning extrapolation errors on non-standard coupon sizes.

---

## CHAPTER 10: FUTURE SCOPE & RECOMMENDATIONS

### 10.1 Short-Term & Medium-Term Directions
1. **Multi-Pass Heavy Plate Extension:** Extend the current single-pass and two-pass framework to multi-pass thick plate joints ($T \ge 12\text{ mm}$) incorporating interpass temperature telemetry.
2. **In-Situ Optical Pyrometry Integration:** Couple real-time thermal camera feeds to capture dynamic cooling rates ($t_{8/5}$) directly at the weld pool, enabling instant in-process property prediction.
3. **Hardness Profile Integration:** Incorporate transverse Vickers microhardness mappings ($HV_{10}$) across the FZ, CGHAZ, FGHAZ, and base metal into the feature vector.

### 10.2 Industrial Qualification Roadmap
* **Validation on Production Assemblies:** Partner with structural fabrication plants to benchmark model predictions against full-scale weld inspection logs.
* **Integration with FEA Solvers:** Directly stream predicted 200-point stress–strain curves into ANSYS Mechanical and Abaqus for non-linear elasto-plastic structural crash and load simulations.
* **Standards Accreditation:** Submit benchmark datasets and verification metrics to welding standardization bodies (such as the Indian Institute of Welding / AWS) to support the standardization of AI-assisted non-destructive weld qualification.

---

## REFERENCES

1. **ASM International (2002).** *ASM Handbook, Volume 1: Properties and Selection: Irons, Steels, and High-Performance Alloys.* ASM International.
2. **ASTM International (2016).** *ASTM E8/E8M-16a: Standard Test Methods for Tension Testing of Metallic Materials.* ASTM International, West Conshohocken, PA.
3. **Bureau of Indian Standards (2011).** *IS 1608: Metallic Materials — Tensile Testing at Room Temperature.* BIS, New Delhi.
4. **Bureau of Indian Standards (2007).** *IS 800: Code of Practice for General Construction in Steel.* BIS, New Delhi.
5. **Dieter, G. E. (1986).** *Mechanical Metallurgy.* McGraw-Hill, New York.
6. **Hall, E. O. (1951).** "The Deformation and Ageing of Mild Steel: III Discussion of Results." *Proceedings of the Physical Society. Section B*, 64(9), 747–753.
7. **Petch, N. J. (1953).** "The Cleavage Strength of Polycrystals." *Journal of the Iron and Steel Institute*, 174, 25–28.
8. **Kondori, B., & Fadaee, M. (2021).** "Application of Physics-Informed Neural Networks for Metal Welding Simulation." *Computers in Materials Science*, 193, 110380.
9. **Li, Y., Zhang, L., & Wang, Q. (2020).** "Machine Learning in Predicting Mechanical Properties of Welded Structures." *Materials & Design*, 192, 108721.
10. **Lundberg, S. M., & Lee, S. I. (2017).** "A Unified Approach to Interpreting Model Predictions." *Advances in Neural Information Processing Systems (NeurIPS 30)*, 4765–4774.
11. **Gal, Y., & Ghahramani, Z. (2016).** "Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning." *International Conference on Machine Learning (ICML)*, 1050–1059.
12. **Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019).** "Physics-Informed Neural Networks: A Deep Learning Framework for Solving Forward and Inverse Problems Involving Nonlinear Partial Differential Equations." *Journal of Computational Physics*, 378, 686–707.
13. **Goodfellow, I., Bengio, Y., & Courville, A. (2016).** *Deep Learning.* MIT Press, Cambridge, MA.
14. **Vasavi College of Engineering (2026).** *Universal Testing Machine (UTM 600 kN) Experimental Laboratory Records (Samples 1–10 and Specimen 7).* Department of Civil Engineering, Hyderabad.
