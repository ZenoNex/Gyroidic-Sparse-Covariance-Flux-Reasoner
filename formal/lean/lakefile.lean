import Lake
open Lake DSL

package gyroidic_invariants where
  leanOptions := #[
    ⟨`autoImplicit, false⟩
  ]

@[default_target]
lean_lib GyroidicInvariants where
  roots := #[`GyroidicInvariants]
