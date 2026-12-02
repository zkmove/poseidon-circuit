//! Using `poseidon::hash2` inside an existing circuit.
//!
//! The circuit already owns an advice column (`io`), an instance column and a
//! `Pow5Chip` config. It computes two chained hashes with the same chip:
//!
//! ```text
//! h1 = Poseidon2([a, b], domain = 0)
//! h2 = Poseidon2([h1, c], domain = 0)
//! ```
//!
//! and exposes `[a, b, c, h2]` as public inputs.
//!
//! Run:
//! ```text
//! cargo run -p poseidon-circuit --example hash2_existing
//! ```

use ff::Field;
use halo2_proofs::{
    circuit::{Layouter, SimpleFloorPlanner, Value},
    dev::MockProver,
    plonk::{
        Advice, Circuit, Column, ConstraintSystem, ErrorFront as Error, Instance,
    },
};
use poseidon_circuit::{
    hash2, poseidon::{PermuteChip, Pow5Chip, Pow5Config},
    Bn256Fr as Fr, Hashable,
};

type Pow5 = Pow5Chip<Fr, 3, 2>;
type Spec = <Fr as Hashable>::SpecType;

#[derive(Clone, Debug)]
struct ChainedHash {
    a: Value<Fr>,
    b: Value<Fr>,
    c: Value<Fr>,
}

/// An "existing" circuit config: the permutation chip plus the circuit's own
/// I/O columns.
#[derive(Clone, Debug)]
struct Config {
    chip: Pow5Config<Fr, 3, 2>,
    io: Column<Advice>,
    instance: Column<Instance>,
}

impl Circuit<Fr> for ChainedHash {
    type Config = Config;
    type FloorPlanner = SimpleFloorPlanner;

    fn without_witnesses(&self) -> Self {
        Self {
            a: Value::unknown(),
            b: Value::unknown(),
            c: Value::unknown(),
        }
    }

    fn configure(meta: &mut ConstraintSystem<Fr>) -> Self::Config {
        // 1. The permutation chip (4 advice, 6 fixed + selectors).
        let chip = <Pow5 as PermuteChip<Fr, Spec, 3, 2>>::configure(meta);

        // 2. Circuit-owned I/O columns.
        let io = meta.advice_column();
        let instance = meta.instance_column();
        meta.enable_equality(io);
        meta.enable_equality(instance);

        // 3. `hash2` needs a constants column to bind the capacity/domain.
        let constants = meta.fixed_column();
        meta.enable_constant(constants);

        Config { chip, io, instance }
    }

    fn synthesize(
        &self,
        config: Self::Config,
        mut layouter: impl Layouter<Fr>,
    ) -> Result<(), Error> {
        let io = config.io;
        let chip = <Pow5 as PermuteChip<Fr, Spec, 3, 2>>::construct(config.chip);

        // Witness inputs in the circuit's own column.
        let (a, b, c) = layouter.assign_region(
            || "inputs",
            |mut region| {
                let a = region.assign_advice(|| "a", io, 0, || self.a)?;
                let b = region.assign_advice(|| "b", io, 1, || self.b)?;
                let c = region.assign_advice(|| "c", io, 2, || self.c)?;
                Ok((a, b, c))
            },
        )?;

        // h1 = Poseidon2(a, b); `io` is reused as the scratch column for the
        // capacity cell. The digest is an `AssignedCell` in the chip.
        let h1 = hash2::<Fr, Spec, _>(
            &chip,
            &mut layouter,
            io,
            a.clone(),
            b.clone(),
            Fr::ZERO,
        )?;

        // h2 = Poseidon2(h1, c). The gadget output can feed the next call
        // directly: the chip's state columns are equality-enabled.
        let h2 = hash2::<Fr, Spec, _>(
            &chip,
            &mut layouter,
            io,
            h1,
            c.clone(),
            Fr::ZERO,
        )?;

        // Bind the inputs and the final digest to public inputs.
        layouter.constrain_instance(a.cell(), config.instance, 0)?;
        layouter.constrain_instance(b.cell(), config.instance, 1)?;
        layouter.constrain_instance(c.cell(), config.instance, 2)?;
        layouter.constrain_instance(h2.cell(), config.instance, 3)?;
        Ok(())
    }
}

fn main() {
    let a = Fr::from(1u64);
    let b = Fr::from(2u64);
    let c = Fr::from(3u64);

    let h1 = Fr::hash_with_domain([a, b], Fr::zero());
    let h2 = Fr::hash_with_domain([h1, c], Fr::zero());

    let circuit = ChainedHash {
        a: Value::known(a),
        b: Value::known(b),
        c: Value::known(c),
    };

    let mut cs = ConstraintSystem::<Fr>::default();
    let _ = ChainedHash::configure(&mut cs);
    println!(
        "columns: advice={} fixed={} instance={} selectors={}",
        cs.num_advice_columns(),
        cs.num_fixed_columns(),
        cs.num_instance_columns(),
        cs.num_selectors(),
    );

    let k = 7; // 2 permutations * 38 rows
    let prover = MockProver::run(k, &circuit, vec![vec![a, b, c, h2]]).unwrap();
    prover.assert_satisfied();
    println!("h1 = {h1:?}");
    println!("h2 = {h2:?}");
    println!("MockProver: satisfied");
}
