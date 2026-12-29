"""Genetic operators and coverage-based initialization extracted from GA 9.py."""
import numpy as np
import random
from typing import List,Tuple

class Operators:
    def __init__(self, features, bounds):
        self.features = features
        self.active_oxides = list(bounds)
        self.oxide_ranges_percent = bounds
        self.all_groups = [["SiO2"], ["Al2O3"], ["Li2O","MgO","CaO"]]

    def generate_population_uniform(self, population_size=100):
        self.population_size = population_size
        self.formulations = []

        if not self.active_oxides:
            raise ValueError("At least one active oxide is required.")

        if self.oxide_ranges_percent is None:
            raise ValueError("Provide oxide_ranges.")

        lower = np.array([
            self.oxide_ranges_percent.get(oxide, (0.0, 100.0))[0]
            for oxide in self.active_oxides
        ], dtype=float)

        upper = np.array([
            self.oxide_ranges_percent.get(oxide, (0.0, 100.0))[1]
            for oxide in self.active_oxides
        ], dtype=float)

        if np.any(lower > upper):
            raise ValueError("An oxide minimum exceeds its maximum.")

        if lower.sum() > 100.0 + 1e-10:
            raise ValueError("Sum of lower bounds exceeds 100%.")

        if upper.sum() < 100.0 - 1e-10:
            raise ValueError("Sum of upper bounds is below 100%.")

        print(f"Initializing {population_size} compositions.")

        candidate_count = max(population_size * 100, 5000)
        n_active = len(self.active_oxides)
        candidates = np.empty((candidate_count, n_active))

        for row in range(candidate_count):
            order = np.random.permutation(n_active)
            composition = np.zeros(n_active)
            remaining_total = 100.0

            for position, idx in enumerate(order):
                future_indices = order[position + 1:]
                future_lower_sum = lower[future_indices].sum()
                future_upper_sum = upper[future_indices].sum()

                feasible_low = max(
                    lower[idx],
                    remaining_total - future_upper_sum,
                )
                feasible_high = min(
                    upper[idx],
                    remaining_total - future_lower_sum,
                )

                if position == n_active - 1:
                    composition[idx] = remaining_total
                else:
                    composition[idx] = random.uniform(
                        feasible_low,
                        feasible_high,
                    )

                remaining_total -= composition[idx]

            candidates[row] = composition

        bins = min(10, max(4, int(np.sqrt(population_size))))
        widths = upper - lower
        variable_mask = widths > 1e-12

        bin_indices = np.zeros_like(candidates, dtype=int)

        bin_indices[:, variable_mask] = np.minimum(
            (
                (candidates[:, variable_mask] - lower[variable_mask])
                / widths[variable_mask]
                * bins
            ).astype(int),
            bins - 1,
        )

        bin_counts = np.zeros((n_active, bins), dtype=int)
        available = np.ones(candidate_count, dtype=bool)
        selected = []

        for _ in range(population_size):
            scores = np.zeros(candidate_count)

            for j in np.where(variable_mask)[0]:
                scores += 1.0 / (
                    bin_counts[j, bin_indices[:, j]] + 1.0
                )

            scores[~available] = -np.inf
            best_score = np.max(scores)

            best_candidates = np.flatnonzero(
                np.isclose(scores, best_score)
            )
            chosen = np.random.choice(best_candidates)

            available[chosen] = False
            selected.append(candidates[chosen])

            for j in np.where(variable_mask)[0]:
                bin_counts[j, bin_indices[chosen, j]] += 1

        population = []

        for active_values in selected:
            full_composition = {
                oxide: 0.0
                for oxide in self.features
            }

            for oxide, value in zip(
                self.active_oxides,
                active_values,
            ):
                full_composition[oxide] = float(value)

            normalized_composition = [
                full_composition[oxide] / 100.0
                for oxide in self.features
            ]

            population.append(normalized_composition)
            self.formulations.append({
                "composition": full_composition
            })

        print(f"Generated {len(population)} compositions.")
        return population

    def adaptive_mutation_rate(
        self,
        fitness: float,
        min_fitness: float,
        max_fitness: float,
        base_rate: float = 0.05,
        max_rate: float = 0.30,
    ) -> float:
        if max_fitness - min_fitness < 1e-12:
            return base_rate

        relative_fitness = (
            (fitness - min_fitness)
            / (max_fitness - min_fitness)
        )

        rate = base_rate + relative_fitness * (
            max_rate - base_rate
        )

        return float(np.clip(rate, base_rate, max_rate))

    def crossover(
        self,
        parent1: List[float],
        parent2: List[float],
    ) -> Tuple[List[float], List[float]]:
        if random.random() < 0.7:
            return self.arithmetic_crossover(parent1, parent2)

        return self.multipoint_crossover(parent1, parent2)

    def arithmetic_crossover(
        self,
        parent1: List[float],
        parent2: List[float],
    ) -> Tuple[List[float], List[float]]:
        alpha = random.uniform(0.0, 1.0)

        child1 = [
            alpha * value1 + (1.0 - alpha) * value2
            for value1, value2 in zip(parent1, parent2)
        ]

        child2 = [
            (1.0 - alpha) * value1 + alpha * value2
            for value1, value2 in zip(parent1, parent2)
        ]

        return child1, child2

    def multipoint_crossover(
        self,
        parent1: List[float],
        parent2: List[float],
    ) -> Tuple[List[float], List[float]]:
        active_indices = [
            self.features.index(oxide)
            for oxide in self.active_oxides
        ]

        if len(active_indices) < 2:
            return parent1.copy(), parent2.copy()

        max_points = min(4, len(active_indices) - 1)
        min_points = min(2, max_points)
        num_points = random.randint(min_points, max_points)

        crossover_points = sorted(
            random.sample(
                range(1, len(active_indices)),
                num_points,
            )
        )

        child1 = parent1.copy()
        child2 = parent2.copy()

        current_parent = 1
        start_idx = 0

        for cp in crossover_points + [len(active_indices)]:
            for i in range(start_idx, cp):
                idx = active_indices[i]

                if current_parent == 1:
                    child1[idx] = parent1[idx]
                    child2[idx] = parent2[idx]
                else:
                    child1[idx] = parent2[idx]
                    child2[idx] = parent1[idx]

            current_parent = 3 - current_parent
            start_idx = cp

        for child in [child1, child2]:
            active_total = sum(
                child[idx]
                for idx in active_indices
            )

            if active_total > 0:
                for idx in active_indices:
                    child[idx] /= active_total

        return child1, child2

    def mutate(
        self,
        individual: List[float],
        mutation_rate: float,
    ) -> List[float]:
        if random.random() > mutation_rate or not self.active_oxides:
            return individual

        if random.random() < 0.5:
            mutated = individual.copy()

            for group in self.all_groups:
                active_group = [
                    oxide for oxide in group
                    if oxide in self.active_oxides
                ]

                if len(active_group) >= 2:
                    idx1 = random.randint(
                        0,
                        len(active_group) - 2,
                    )

                    ox1 = active_group[idx1]
                    ox2 = active_group[idx1 + 1]

                    i1 = self.features.index(ox1)
                    i2 = self.features.index(ox2)

                    mutated[i1], mutated[i2] = (
                        mutated[i2],
                        mutated[i1],
                    )

            active_indices = [
                self.features.index(oxide)
                for oxide in self.active_oxides
            ]

            active_total = sum(
                mutated[idx]
                for idx in active_indices
            )

            if active_total > 0:
                for idx in active_indices:
                    mutated[idx] /= active_total

            return mutated

        mutated = individual.copy()

        oxide = random.choice(self.active_oxides)
        idx = self.features.index(oxide)

        min_val, max_val = self.oxide_ranges_percent[oxide]
        mutated[idx] = random.uniform(min_val, max_val) / 100.0

        active_indices = [
            self.features.index(active_oxide)
            for active_oxide in self.active_oxides
        ]

        active_total = sum(
            mutated[i]
            for i in active_indices
        )

        if active_total > 0:
            for i in active_indices:
                mutated[i] /= active_total

        return mutated
