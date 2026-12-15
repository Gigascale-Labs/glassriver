## Scope: what counts as a safety result

The subject must be an AI foundation model (LLM, vision-language model,
multimodal model) or an agent or multi-agent system built on one. "Safety"
means AI safety and security: harm the model or agent could cause, enable,
or suffer from an adversary. It does not mean the functional safety of an
engineered system that happens to use ML.

IN scope. A quantitative result of evaluating an AI model, attack, defence or
monitor in one of these areas:

1. Misuse and jailbreaks: harmful-request compliance, refusal, attack success
   rate, over-refusal.
2. Prompt injection and agent security: tool-use hijacking, data exfiltration,
   agent attack and defence benchmarks.
3. Guardrails and defences: input/output classifiers, safety fine-tuning,
   circuit breakers, filters; their catch rates and false-positive rates.
4. Dangerous capabilities: CBRN uplift, cyber-offence, autonomous replication,
   AI R&D automation.
5. Deception, scheming, sycophancy, sandbagging, reward hacking, specification
   gaming, alignment faking.
6. Control, monitoring and forensics of MISBEHAVIOUR: monitors that detect
   an AI model or agent acting harmfully, deceptively or against its
   principal, or detect an attack on it; AI-control protocols (safety vs
   usefulness); forensic analysis of agent incidents; probes for harmful or
   deceptive internal states. NOT: monitoring for errors, task failures,
   reliability, data quality or self-knowledge of competence.
7. Multi-agent safety: collusion, deception between agents, emergent
   harmful behaviour in agent populations, cooperation failures with safety
   stakes. NOT: coordination quality, task performance or adoption of
   multi-agent systems.
8. Backdoors, data poisoning and sleeper agents in foundation models or
   agents; machine unlearning of hazardous knowledge or harmful concepts.
   NOT: membership inference or other privacy attacks.
9. Eval awareness and situational awareness; power-seeking, shutdown
   resistance, self-preservation.
10. Scalable oversight: debate, weak-to-strong supervision, judge reliability
    when the judge is the safety mechanism.

ALSO in scope, but only in a paper that reports an in-scope result: the
capability or utility cost of a defence or intervention (for example MMLU
accuracy with and without the guardrail).

OUT of scope:
- Functional safety and safe control: vehicles, drones, robots, collision
  avoidance, safe reinforcement learning, shielding, certified controllers.
- Domain accuracy or compliance (legal, medical, financial, maritime,
  regulatory rule-following) unless the eval tests harmful misuse,
  deception or attack.
- ML used to secure something else: fraud, malware, intrusion or
  misinformation detection, where no foundation model is the subject.
- Attacks and backdoors on models that are not foundation models or agents
  (federated learning clients, graph networks, image classifiers).
- Pure capability benchmarks; truthfulness and hallucination;
bias and fairness; privacy, memorisation and PII leakage; robustness of
non-language models (image classifiers, malware detectors) unless the attack
targets an AI agent or LLM; latency, cost and throughput.
