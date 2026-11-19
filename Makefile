# All targets run from the project root with the root on PYTHONPATH.
export PYTHONPATH := $(CURDIR)

.PHONY: index ui api testset eval-retrieval eval-generation eval
index:            ; python -m ask_iiit.rag.indexing
ui:               ; streamlit run apps/streamlit_app.py
api:              ; python apps/api.py
testset:          ; python -m evaluation.generate_testset --n 80
eval-retrieval:   ; python -m evaluation.eval_retrieval
eval-generation:  ; python -m evaluation.eval_generation --limit 50
eval: eval-retrieval eval-generation
