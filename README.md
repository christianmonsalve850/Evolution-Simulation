# Evolution Simulation (CS440)

**Evolution Simulation** is a natural selection simulation built with Python and Blender. It demonstrates evolutionary principles through agent-based modeling in a 3D environment where autonomous agents compete for resources, reproduce, and evolve over generations based on environmental pressures.

---

## 🚀 Overview

The simulation creates a visual world where agents must navigate obstacles to find food while managing energy. Over time, a genetic algorithm drives the evolution of traits like speed, vision radius, and size, while Deep Q-Networks (DQN) allow agents to learn survival behaviors during their lifetimes.

---

## 🎯 Key Objectives

- **Demonstrate Natural Selection:** Show how traits shift due to resource scarcity and selection pressure.
- **Model Survival Behaviors:** Agents search for food within a vision radius, consume energy while moving, and risk death from starvation or predation.
- **Simulate Reproduction Dynamics:** Agents reach maturity and must meet food thresholds to reproduce; mating occurs via proximity-based detection.
- **Multi-Generational Data Tracking:** Log population statistics and trait distributions (vision, speed, size) across generations for analysis.

---

## 🛠️ Tech Stack & Materials

- **Language:** Python
- **Visualization:** Blender API (`bpy`) for 3D rendering and scene management
- **Libraries:** NumPy, Mathutils, PyTorch (DQN), Matplotlib (for analysis)
- **Algorithms:**
  - A* search for obstacle-aware pathfinding
  - Genetic Algorithm (fitness selection + mutation) for evolution
  - Reinforcement Learning (DQN) for within-lifetime behavior learning

---

## 📊 Summary of Results

- **Efficiency:** Agents learned higher food-acquisition rates and improved energy efficiency over time.
- **Environmental Adaptation:** Under food scarcity, agents evolved to be larger and slower to conserve energy.
- **Predation Effects:** With predators present, agents trended toward higher vision radii, smaller sizes, and increased speed to improve evasion.
- **Non-Random Evolution:** Logged data show trait changes are driven by selection pressure rather than pure stochastic drift.

---

## 👥 Authors & Roles

- **Christian Monsalve:** Team-lead, full‑stack designer, implementer, analyst
- **David Comer:** Project implementer, GA researcher
- **Sophia Hou:** Project writer, A* implementer, pathfinding researcher
- **Dhruv Patel:** Implementer / analyst
- **Frank Pena:** Project writer

---

## 💡 Lessons Learned

- **Blender Scripting:** Programmatic creation and real-time visualization using Blender's API.
- **AI Integration:** Combining pathfinding (A*), reinforcement learning (DQN), and long-term evolution (GA) in a single simulation.
- **Software Engineering:** Value of version control, modular OOP design, and tests in complex simulation projects.

---

## ⚠️ Reproducibility Note

This simulation is computationally intensive and tuned for long-running local experiments.
Running full experiments may take several minutes to hours depending on hardware.
