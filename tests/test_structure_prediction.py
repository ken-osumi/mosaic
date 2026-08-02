import jax
import jax.numpy as jnp

from mosaic.losses.structure_prediction import StructureModelOutput


def test_to_structure_preserves_discontiguous_residue_indices():
    n_residues = 4
    atom37_mask = jnp.zeros((n_residues, 37)).at[:, 1].set(1)
    output = StructureModelOutput(
        distogram_logits=jnp.zeros((n_residues, n_residues, 1)),
        distogram_bins=jnp.zeros(1),
        plddt=jnp.ones(n_residues),
        pae=jnp.zeros((n_residues, n_residues)),
        pae_logits=jnp.zeros((n_residues, n_residues, 1)),
        pae_bins=jnp.zeros(1),
        structure_coordinates=jnp.zeros((n_residues, 37, 3)),
        backbone_coordinates=jnp.zeros((n_residues, 4, 3)),
        full_sequence=jax.nn.one_hot(jnp.zeros(n_residues, dtype=jnp.int32), 20),
        asym_id=jnp.zeros(n_residues, dtype=jnp.int32),
        residue_idx=jnp.array([4, 5, 10, 11]),
        atom37_coords=jnp.zeros((n_residues, 37, 3)),
        atom37_mask=atom37_mask,
    )

    structure = output.to_structure()

    assert [residue.seqid.num for residue in structure[0][0]] == [4, 5, 10, 11]


def test_interaction_prediction_score_takes_d0_from_the_scoring_residue():
    """ipSAE's d0 belongs to residue i, not to its partner j.

    Dunbrack eqn. (15) adjusts d0 by the number of interchain partners the
    SCORING residue has, so that a residue sitting in a large confident
    interface is scored more leniently. If d0 broadcasts onto the column, the
    leniency follows the partner instead and the size weighting is inverted.

    Checked against an independent NumPy evaluation of the same equation.
    """
    import numpy as np

    from mosaic.losses.structure_prediction import interaction_prediction_score

    rng = np.random.default_rng(0)
    n_binder, n_target, n_bins = 12, 40, 64
    n = n_binder + n_target
    bin_centers = np.linspace(0.25, 31.75, n_bins)
    logits = rng.normal(0.0, 0.5, size=(n, n, n_bins))
    logits[:n_binder, n_binder:, :8] += 3.0
    logits[n_binder:, :n_binder, :8] += 3.0
    logits[:, :, 40:] += 1.0
    asym_id = np.concatenate([np.zeros(n_binder), np.ones(n_target)]).astype(np.int32)
    cutoff = 10.0

    # Reference: eqn. (15) with d0 indexed by the row.
    probs = np.exp(logits - logits.max(-1, keepdims=True))
    probs /= probs.sum(-1, keepdims=True)
    pae = np.sum(probs * bin_centers, axis=-1)
    pair_mask = (asym_id[:, None] != asym_id[None, :]) & (pae < cutoff)
    n_residues = pair_mask.sum(-1, keepdims=True)
    d0 = 1.24 * (np.clip(n_residues, 27, None) - 15) ** (1.0 / 3) - 1.8
    tm = np.sum(
        probs * (1.0 / (1 + np.square(bin_centers) / np.square(d0[:, :, None]))),
        axis=-1,
    )
    expected = np.sum(tm * (pair_mask / (1e-8 + n_residues)), axis=-1)

    got = np.asarray(
        interaction_prediction_score(
            logits=jnp.asarray(logits),
            bin_centers=jnp.asarray(bin_centers),
            asym_id=jnp.asarray(asym_id),
            pae_cutoff=cutoff,
        )
    )

    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)
