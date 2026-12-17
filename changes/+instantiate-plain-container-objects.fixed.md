A task whose default is a list or dict holding a function or another object (a
list of transforms, say, as a default or bound by `functools.partial`) now runs
on Hydra 1.4 as it does on Hydra 1.3. Hydra 1.4 refuses to build a plain list
or dict holding an object, so the task failed with `UnsupportedValueType`
before it started; mushin now builds such a container allowing objects, as
Hydra 1.3 did, before Hydra instantiates it.
