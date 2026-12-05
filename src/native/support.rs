//! Validated geometry/topology support metadata, independent of data visibility.
//!
//! Native factories seal every public field's exact integer/f64 bit pattern,
//! source configuration, and generation requirements. Export verifies that seal
//! in O(inputs + outputs + edges), without repeating geometry or neighbor work.
//! This is provenance for in-memory factory results, not validation of untrusted
//! JSON. Document consumers must still validate their full serialized contract.
use super::*;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

#[derive(Clone, Debug)]
pub(super) struct FactoryProvenance {
    configuration: String,
    visits: usize,
    evaluated_sites: usize,
    digest: [u8; 32],
}

impl FactoryProvenance {
    fn new(grid: &NativeGrid, visits: usize, evaluated_sites: usize) -> Self {
        Self {
            configuration: grid.configuration_id().to_owned(),
            visits,
            evaluated_sites,
            digest: [0; 32],
        }
    }

    fn check_grid(&self, grid: &NativeGrid) -> Result<()> {
        if self.configuration != grid.configuration_id() {
            return Err(NativeError::Parameter(
                "stencil belongs to another grid configuration",
            ));
        }
        if self.visits > grid.limits.max_visits || self.evaluated_sites > grid.limits.max_sites {
            return Err(NativeError::ResourceLimit);
        }
        Ok(())
    }

    fn hash(&self, kind: &[u8]) -> Sha256 {
        let mut hash = Sha256::new();
        hash.update(b"catalan-native-stencil-provenance-v1\0");
        hash.update(kind);
        hash.update((self.configuration.len() as u64).to_le_bytes());
        hash.update(self.configuration.as_bytes());
        hash.update((self.visits as u64).to_le_bytes());
        hash.update((self.evaluated_sites as u64).to_le_bytes());
        hash
    }
}

fn hash_ranks(hash: &mut Sha256, ranks: &[u128]) {
    hash.update((ranks.len() as u64).to_le_bytes());
    for &rank in ranks {
        hash.update(rank.to_le_bytes());
    }
}

fn hash_indices(hash: &mut Sha256, indices: &[u32]) {
    hash.update((indices.len() as u64).to_le_bytes());
    for &index in indices {
        hash.update(index.to_le_bytes());
    }
}

fn hash_areas(hash: &mut Sha256, areas: &[f64]) {
    hash.update((areas.len() as u64).to_le_bytes());
    for &area in areas {
        hash.update(area.to_bits().to_le_bytes());
    }
}

fn graph_digest(stencil: &HexStencil, provenance: &FactoryProvenance) -> [u8; 32] {
    let mut hash = provenance.hash(b"one-ring\0");
    hash.update([stencil.level]);
    hash_ranks(&mut hash, &stencil.input_ranks);
    hash_ranks(&mut hash, &stencil.output_ranks);
    hash.update((stencil.indices.len() as u64).to_le_bytes());
    for row in &stencil.indices {
        for index in row {
            hash.update(index.to_le_bytes());
        }
    }
    hash.update((stencil.degrees.len() as u64).to_le_bytes());
    hash.update(&stencil.degrees);
    hash.finalize().into()
}

fn geometric_digest(
    stencil: &GeometricHierarchyStencil,
    provenance: &FactoryProvenance,
) -> [u8; 32] {
    let mut hash = provenance.hash(b"geometric\0");
    hash.update([
        match stencil.relation {
            HierarchyRelation::Parents => 0,
            HierarchyRelation::Children => 1,
        },
        stencil.input_level,
        stencil.output_level,
    ]);
    hash_ranks(&mut hash, &stencil.input_ranks);
    hash_ranks(&mut hash, &stencil.output_ranks);
    hash_indices(&mut hash, &stencil.offsets);
    hash_indices(&mut hash, &stencil.indices);
    hash_areas(&mut hash, &stencil.overlap_areas);
    hash_areas(&mut hash, &stencil.input_areas);
    hash_areas(&mut hash, &stencil.output_areas);
    hash.update((stencil.central_inputs.len() as u64).to_le_bytes());
    for index in &stencil.central_inputs {
        match index {
            None => hash.update([0]),
            Some(index) => {
                hash.update([1]);
                hash.update(index.to_le_bytes());
            }
        }
    }
    hash.update((stencil.cyclic_inputs.len() as u64).to_le_bytes());
    for row in &stencil.cyclic_inputs {
        hash_indices(&mut hash, row);
    }
    hash.finalize().into()
}

fn check_budget(grid: &NativeGrid, inputs: usize, outputs: usize, edges: usize) -> Result<()> {
    if inputs > grid.limits.max_zones
        || outputs > grid.limits.max_zones
        || edges > grid.limits.max_visits
        || inputs >= i32::MAX as usize
        || outputs >= i32::MAX as usize
        || edges > i32::MAX as usize
    {
        return Err(NativeError::ResourceLimit);
    }
    Ok(())
}

fn check_ranks(grid: &NativeGrid, level: u8, ranks: &[u128]) -> Result<u128> {
    let population = grid.count_zones(level)?;
    if ranks.is_empty()
        || ranks.windows(2).any(|p| p[0] >= p[1])
        || ranks.iter().any(|&rank| rank >= population)
    {
        return Err(NativeError::Parameter("invalid stencil rank domain"));
    }
    Ok(population)
}

fn text_ids(grid: &NativeGrid, level: u8, ranks: &[u128]) -> Result<Vec<String>> {
    ranks
        .iter()
        .map(|&rank| grid.text_id(grid.zone_at_rank(level, rank)?))
        .collect()
}

fn support_base(
    grid: &NativeGrid,
    input_level: u8,
    output_level: u8,
    input_ranks: &[u128],
    output_ranks: &[u128],
    scope: &str,
) -> Result<Value> {
    let required = text_ids(grid, input_level, input_ranks)?;
    let outputs = text_ids(grid, output_level, output_ranks)?;
    // Factory ranks are sorted. Merge ranks rather than building a second
    // string-keyed set; different levels always have different full text IDs.
    let mut output_cursor = 0;
    let halo = required
        .iter()
        .zip(input_ranks)
        .filter_map(|(id, &rank)| {
            if input_level != output_level {
                return Some(id);
            }
            while output_cursor < output_ranks.len() && output_ranks[output_cursor] < rank {
                output_cursor += 1;
            }
            (output_ranks.get(output_cursor) != Some(&rank)).then_some(id)
        })
        .collect::<Vec<_>>();
    Ok(json!({
        "schema": "catalan-stencil-support-v1",
        "scope": scope,
        "complete": true,
        "rowComplete": vec![true; output_ranks.len()],
        "requiredInputIds": required,
        "outputIds": outputs,
        "haloIds": halo,
        "inputDomainComplete": input_ranks.len() as u128 == grid.count_zones(input_level)?,
        "outputDomainComplete": output_ranks.len() as u128 == grid.count_zones(output_level)?,
    }))
}

impl HexStencil {
    pub(super) fn seal(mut self, grid: &NativeGrid, visits: usize, evaluated_sites: usize) -> Self {
        let mut provenance = FactoryProvenance::new(grid, visits, evaluated_sites);
        provenance.digest = graph_digest(&self, &provenance);
        self.provenance = Some(provenance);
        self
    }

    /// Verify the complete native one-ring and export its required input IDs.
    ///
    /// `haloIds` is `requiredInputIds` minus `outputIds`, using full text ID
    /// equality. Completeness describes topology, not observation visibility.
    /// Factory provenance verifies every field and the source configuration
    /// without repeating neighbor queries. It also enforces generation resource
    /// requirements when exporting with another instance of the same grid.
    pub fn support_document(&self, grid: &NativeGrid) -> Result<Value> {
        let edges = self
            .output_ranks
            .len()
            .checked_mul(7)
            .ok_or(NativeError::Overflow)?;
        check_budget(grid, self.input_ranks.len(), self.output_ranks.len(), edges)?;
        check_ranks(grid, self.level, &self.input_ranks)?;
        check_ranks(grid, self.level, &self.output_ranks)?;
        if self.indices.len() != self.output_ranks.len()
            || self.degrees.len() != self.output_ranks.len()
            || self
                .indices
                .iter()
                .flatten()
                .any(|&j| j as usize >= self.input_ranks.len())
        {
            return Err(NativeError::Parameter("invalid one-ring stencil shape"));
        }
        let provenance = self.provenance.as_ref().ok_or(NativeError::Parameter(
            "stencil lacks native factory provenance",
        ))?;
        provenance.check_grid(grid)?;
        if graph_digest(self, provenance) != provenance.digest {
            return Err(NativeError::Parameter(
                "one-ring stencil fields changed after construction",
            ));
        }
        support_base(
            grid,
            self.level,
            self.level,
            &self.input_ranks,
            &self.output_ranks,
            "topological-one-ring",
        )
    }
}

impl GeometricHierarchyStencil {
    pub(super) fn seal(mut self, grid: &NativeGrid, visits: usize, evaluated_sites: usize) -> Self {
        let mut provenance = FactoryProvenance::new(grid, visits, evaluated_sites);
        provenance.digest = geometric_digest(&self, &provenance);
        self.provenance = Some(provenance);
        self
    }

    fn check_integrity(&self) -> Result<&FactoryProvenance> {
        let provenance = self.provenance.as_ref().ok_or(NativeError::Parameter(
            "stencil lacks native factory provenance",
        ))?;
        if geometric_digest(self, provenance) != provenance.digest {
            return Err(NativeError::Parameter(
                "geometric stencil fields changed after construction",
            ));
        }
        Ok(provenance)
    }

    /// Local input indices for each parent row, ascending by global input rank.
    /// This order is independent of the physical central/cyclic input roles.
    pub fn parent_input_order(&self) -> Result<Vec<Vec<u32>>> {
        if self.relation != HierarchyRelation::Parents {
            return Err(NativeError::Parameter(
                "parent input order requires parent relation",
            ));
        }
        self.check_integrity()?;
        Ok(self
            .offsets
            .windows(2)
            .map(|p| {
                // The verified factory CSR is already ascending by global
                // input rank; copying preserves that order without sorting.
                self.indices[p[0] as usize..p[1] as usize].to_vec()
            })
            .collect())
    }

    /// Verify spherical overlaps and export output and input coverage fractions.
    ///
    /// `haloIds` is `requiredInputIds` minus `outputIds`, using full text ID
    /// equality. Thus cross-level hierarchy halos contain every required input.
    /// Complete output support does not imply complete input-column coverage
    /// for a patch, and neither flag describes observation visibility.
    /// Factory provenance verifies every field's exact bits and originating
    /// configuration in linear time, without any metric or topology queries.
    /// Recorded traversal/site requirements still enforce the supplied grid's
    /// resource limits. This does not replace untrusted JSON validation.
    pub fn support_document(&self, grid: &NativeGrid) -> Result<Value> {
        check_budget(
            grid,
            self.input_ranks.len(),
            self.output_ranks.len(),
            self.indices.len(),
        )?;
        check_ranks(grid, self.input_level, &self.input_ranks)?;
        check_ranks(grid, self.output_level, &self.output_ranks)?;
        self.check_integrity()?.check_grid(grid)?;
        let output_fractions = self
            .offsets
            .windows(2)
            .enumerate()
            .map(|(i, p)| {
                self.overlap_areas[p[0] as usize..p[1] as usize]
                    .iter()
                    .sum::<f64>()
                    / self.output_areas[i]
            })
            .collect::<Vec<_>>();
        let mut input_fractions = vec![0.0; self.input_ranks.len()];
        for (&j, &area) in self.indices.iter().zip(&self.overlap_areas) {
            input_fractions[j as usize] += area;
        }
        for (sum, area) in input_fractions.iter_mut().zip(&self.input_areas) {
            *sum /= area;
        }
        let input_complete = input_fractions
            .iter()
            .map(|&fraction| (fraction - 1.0).abs() <= OVERLAP_CLOSURE_TOLERANCE)
            .collect::<Vec<_>>();
        let mut support = support_base(
            grid,
            self.input_level,
            self.output_level,
            &self.input_ranks,
            &self.output_ranks,
            "geometric-relative-closure",
        )?;
        support["outputCoverageFractions"] = json!(output_fractions);
        support["inputCoverageFractions"] = json!(input_fractions);
        support["inputComplete"] = json!(input_complete);
        support["coverageTolerance"] = json!(OVERLAP_CLOSURE_TOLERANCE);
        Ok(support)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn support_export_performs_no_geometric_center_evaluations() {
        for family in [
            Family::Hexagon,
            Family::Hexagon4,
            Family::Hexagon7,
            Family::Hexagon13,
        ] {
            let grid = NativeGrid::icosahedral(family).unwrap();
            let stencil = grid
                .geometric_hierarchy_stencil(1, HierarchyRelation::Parents, None)
                .unwrap();
            geometric_stencil::CENTER_EVALUATIONS.with(|count| {
                assert!(
                    count.get() > 0,
                    "instrumentation observes factory geometry work"
                );
                count.set(0);
            });
            stencil.support_document(&grid).unwrap();
            stencil.support_document(&grid).unwrap();
            geometric_stencil::CENTER_EVALUATIONS.with(|count| assert_eq!(count.get(), 0));
        }
    }

    #[test]
    fn recorded_factory_requirements_preserve_visit_and_site_budget_rejections() {
        let grid = NativeGrid::icosahedral(Family::Hexagon).unwrap();
        let stencil = grid
            .geometric_hierarchy_stencil(1, HierarchyRelation::Parents, None)
            .unwrap();
        let provenance = stencil.provenance.as_ref().unwrap();
        let zone_budget = stencil.input_ranks.len().max(stencil.output_ranks.len());
        assert!(provenance.visits > stencil.indices.len().max(zone_budget));
        assert!(provenance.evaluated_sites > 1);
        let exact = Limits {
            max_zones: zone_budget,
            max_visits: provenance.visits,
            max_sites: provenance.evaluated_sites,
        };
        let make_grid = |limits| {
            NativeGrid::new(grid.mesh().clone(), grid.family(), grid.surface(), limits).unwrap()
        };
        stencil.support_document(&make_grid(exact)).unwrap();
        for limits in [
            Limits {
                max_visits: exact.max_visits - 1,
                ..exact
            },
            Limits {
                max_sites: exact.max_sites - 1,
                ..exact
            },
        ] {
            let limited = make_grid(limits);
            assert!(
                limited
                    .geometric_hierarchy_stencil(1, HierarchyRelation::Parents, None)
                    .is_err()
            );
            assert!(matches!(
                stencil.support_document(&limited),
                Err(NativeError::ResourceLimit)
            ));
        }
    }
}
