=================
Recipe Extensions
=================

A recipe describes algorithm-specific configuration, validation, data
preparation, and the trainer class that executes the algorithm. The shared
:class:`dfactory.BaseTrainer` owns runtime initialization, model and dataloader
construction, gradient accumulation, optimization, checkpointing, metrics, and
model export.

Package an external recipe as a normal Python distribution and publish one
entry point:

.. code-block:: toml

   [project.entry-points."dfactory.recipes"]
   my_recipe = "my_package.recipe:recipe_spec"

The target is a :class:`dfactory.RecipeSpec` with these fields:

``config_type``
   A recipe-owned configuration type providing ``from_mapping(values)``.

``validate_run``
   Validate interactions between recipe parameters and the complete run
   configuration.

``data_factory``
   Build and return :class:`dfactory.RecipeData`. The first release requires a
   map-style dataset; a recipe may also provide a ``collate_fn``. Packing is a
   recipe decision because its layout constraints belong to the algorithm.

``trainer_type``
   A :class:`dfactory.BaseTrainer` subclass. It implements
   ``training_step(batch, context)`` and inherits the common lifecycle.

The entry point value is metadata, not the trainer class itself:

.. code-block:: python

   from dfactory import BaseTrainer, RecipeSpec, StepContext, StepMetrics

   class MyTrainer(BaseTrainer):
       def training_step(self, batch, context: StepContext) -> StepMetrics:
           outputs = context.forward({"input_ids": batch["input_ids"]})
           loss = compute_loss(outputs, batch)
           context.backward(loss)
           return StepMetrics({"loss": float(loss.detach().item())})

   recipe_spec = RecipeSpec(
       name="my_recipe",
       config_type=MyRecipeConfig,
       validate_run=validate_run,
       data_factory=build_data,
       trainer_type=MyTrainer,
       description="My training algorithm.",
   )

The recipe callbacks and trainer constructor are invoked with keyword
arguments:

.. code-block:: text

   validate_run(*, recipe_config, run_config) -> None
   data_factory(*, source, tokenizer, data_config,
                recipe_config, special_tokens) -> RecipeData
   trainer_type(*, run_config, recipe_config, data_factory) -> BaseTrainer

Trainer implementations must not import VeOmni directly. Use
:class:`dfactory.StepContext` inside ``training_step`` for forward, backward,
and reduced-loss operations. Keep the trainer in the recipe package alongside
its config and data modules. Add another recipe trainer only when it has a real
algorithm and runtime contract; dFactory does not publish placeholders for
algorithms it does not yet implement.

Optional auxiliary models
=========================

A recipe with a single model can keep implementing just ``training_step``.
By default, ``BaseTrainer`` leaves the main model unchanged, builds no
auxiliary models and writes no auxiliary checkpoints.

For a recipe with multiple trainable components, choose ownership before
sharding. In :doc:`SolDiff </algo/soldiff>`, the prior head (p) belongs to
the main model and the posterior (q) has its own optimizer.

1. Override ``prepare_main_model(model, tokenizer)`` to attach trainable
   modules that share the main optimizer and checkpoint. Return the model.
2. Return a mapping from stable names to modules from
   ``build_auxiliary_models(model, tokenizer)``. Each name must be a single
   directory name. The trainer shards each module separately without loading
   the main model weights into it. Use ``after_parallelize`` for optional
   sidecar weights. A subsequent checkpoint restore takes precedence.
3. Inside ``training_step``, use ``context.module("p_head")`` to access an
   attached head and ``context.forward_auxiliary("q", inputs)`` to call an
   auxiliary model with its own input signature. ``context.backward(loss)``
   applies accumulation scaling. The trainer copies the main learning rates
   to the auxiliary optimizers, clips gradients per model and updates the
   auxiliary models before the main model and its scheduler.
4. Use ``context.statistics`` to accumulate detached totals across the
   micro-batches of one optimizer step. ``finalize_step_metrics`` runs on
   every rank after the update. Call ``context.reduce_statistics`` with
   matching keys and reductions on all ranks before computing global ratios.

The main checkpoint at ``checkpoints/global_step_N`` owns the shared training
state. Each auxiliary model and optimizer is saved under
``auxiliary/<name>/global_step_N`` relative to that checkpoint. Resume from
the main checkpoint with the same auxiliary names and configurations.
The trainer checks that each restored auxiliary step matches the main step.

On rank zero, ``save_recipe_assets`` writes recipe metadata into
``model_assets``. With ``checkpoint.save_hf_weights=true``,
``export_auxiliary_weights`` receives the final auxiliary CPU state
dictionaries and the main HF export directory.
