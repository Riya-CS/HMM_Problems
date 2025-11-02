import React, { useState } from "react";
import {
  ChevronDown,
  ChevronUp,
  Play,
  Info,
  Table2,
  TrendingUp,
} from "lucide-react";

// Type definitions
interface StateProbs {
  [key: string]: number;
}

interface TransitionMatrix {
  [key: string]: StateProbs;
}

interface EmissionMatrix {
  [key: string]: { [key: string]: number };
}

interface ForwardCalculation {
  step: number;
  state: string;
  observation: string;
  formula: string;
  calculation: string;
  intermediate?: number;
  result: number;
}

interface BackwardCalculation {
  step: number;
  state: string;
  formula: string;
  nextObservation?: string;
  calculation?: string;
  result: number;
}

interface ViterbiCandidate {
  prevState: string;
  calculation: string;
  result: number;
}

interface ViterbiCalculation {
  step: number;
  state: string;
  observation: string;
  formula: string;
  calculation?: string;
  candidates?: ViterbiCandidate[];
  maxProb?: number;
  bestPrev: string;
  result: number;
}

interface ForwardResult {
  alpha: StateProbs[];
  probability: number;
  calculations: ForwardCalculation[];
  states: string[];
  observationSequence: string[];
  pi: StateProbs;
  A: TransitionMatrix;
  B: EmissionMatrix;
}

interface BackwardResult {
  beta: StateProbs[];
  probability: number;
  calculations: BackwardCalculation[];
  states: string[];
  observationSequence: string[];
  pi: StateProbs;
  A: TransitionMatrix;
  B: EmissionMatrix;
}

interface ViterbiResult {
  viterbi: StateProbs[];
  path: { [key: string]: string | null }[];
  bestPath: string[];
  probability: number;
  calculations: ViterbiCalculation[];
  states: string[];
  observationSequence: string[];
  pi: StateProbs;
  A: TransitionMatrix;
  B: EmissionMatrix;
}

const HMMProblems = () => {
  const [expandedProblem, setExpandedProblem] = useState<string | null>(null);
  const [results, setResults] = useState<{ [key: string]: any }>({});
  const [showTables, setShowTables] = useState<{ [key: string]: boolean }>({});

  // Problem 1: Forward Algorithm - Weather and Activities
  const forwardAlgorithm = (): ForwardResult => {
    const states = ["Hot", "Cold"];
    const observationSequence = ["Swimming", "Cooking", "Gaming"];

    const pi: StateProbs = { Hot: 0.6, Cold: 0.4 };
    const A: TransitionMatrix = {
      Hot: { Hot: 0.7, Cold: 0.3 },
      Cold: { Hot: 0.4, Cold: 0.6 },
    };
    const B: EmissionMatrix = {
      Hot: { Swimming: 0.6, Cooking: 0.3, Gaming: 0.1 },
      Cold: { Swimming: 0.1, Cooking: 0.4, Gaming: 0.5 },
    };

    const T = observationSequence.length;
    const alpha: StateProbs[] = Array(T)
      .fill(null)
      .map(() => ({}));
    const calculations: ForwardCalculation[] = [];

    // Step 1: Initialization
    const obs0 = observationSequence[0];
    states.forEach((state) => {
      alpha[0][state] = pi[state] * B[state][obs0];
      calculations.push({
        step: 0,
        state: state,
        observation: obs0,
        formula: `π(${state}) × P(${obs0}|${state})`,
        calculation: `${pi[state]} × ${B[state][obs0]}`,
        result: alpha[0][state],
      });
    });

    // Step 2: Recursion
    for (let t = 1; t < T; t++) {
      const obs = observationSequence[t];
      states.forEach((state) => {
        let sum = 0;
        let details: string[] = [];
        states.forEach((prevState) => {
          const contrib = alpha[t - 1][prevState] * A[prevState][state];
          sum += contrib;
          details.push(
            `α${t}(${prevState}) × P(${state}|${prevState}) = ${alpha[t - 1][
              prevState
            ].toFixed(6)} × ${A[prevState][state]} = ${contrib.toFixed(6)}`
          );
        });
        alpha[t][state] = sum * B[state][obs];
        calculations.push({
          step: t,
          state: state,
          observation: obs,
          formula: `[Σ α${t}(prev) × P(${state}|prev)] × P(${obs}|${state})`,
          calculation: `[${details.join(" + ")}] × ${B[state][obs]}`,
          intermediate: sum,
          result: alpha[t][state],
        });
      });
    }

    let probability = 0;
    states.forEach((state) => {
      probability += alpha[T - 1][state];
    });

    return {
      alpha,
      probability,
      calculations,
      states,
      observationSequence,
      pi,
      A,
      B,
    };
  };

  // Problem 2: Backward Algorithm
  const backwardAlgorithm = (): BackwardResult => {
    const states = ["Energetic", "Tired"];
    const observationSequence = ["Excellent", "Average", "Poor"];

    const pi: StateProbs = { Energetic: 0.5, Tired: 0.5 };
    const A: TransitionMatrix = {
      Energetic: { Energetic: 0.8, Tired: 0.2 },
      Tired: { Energetic: 0.3, Tired: 0.7 },
    };
    const B: EmissionMatrix = {
      Energetic: { Excellent: 0.7, Average: 0.2, Poor: 0.1 },
      Tired: { Excellent: 0.2, Average: 0.2, Poor: 0.6 },
    };

    const T = observationSequence.length;
    const beta: StateProbs[] = Array(T)
      .fill(null)
      .map(() => ({}));
    const calculations: BackwardCalculation[] = [];

    // Initialization
    states.forEach((state) => {
      beta[T - 1][state] = 1;
      calculations.push({
        step: T - 1,
        state: state,
        formula: `β${T}(${state}) = 1`,
        result: 1,
      });
    });

    // Recursion
    for (let t = T - 2; t >= 0; t--) {
      const nextObs = observationSequence[t + 1];
      states.forEach((state) => {
        let sum = 0;
        let details: string[] = [];
        states.forEach((nextState) => {
          const contrib =
            A[state][nextState] *
            B[nextState][nextObs] *
            beta[t + 1][nextState];
          sum += contrib;
          details.push(
            `P(${nextState}|${state}) × P(${nextObs}|${nextState}) × β${
              t + 2
            }(${nextState}) = ${A[state][nextState]} × ${
              B[nextState][nextObs]
            } × ${beta[t + 1][nextState]} = ${contrib.toFixed(6)}`
          );
        });
        beta[t][state] = sum;
        calculations.push({
          step: t,
          state: state,
          nextObservation: nextObs,
          formula: `Σ P(next|${state}) × P(obs|next) × β${t + 2}(next)`,
          calculation: details.join(" + "),
          result: beta[t][state],
        });
      });
    }

    const obs0 = observationSequence[0];
    let probability = 0;
    states.forEach((state) => {
      probability += pi[state] * B[state][obs0] * beta[0][state];
    });

    return {
      beta,
      probability,
      calculations,
      states,
      observationSequence,
      pi,
      A,
      B,
    };
  };

  // Problem 3: Viterbi Algorithm
  const viterbiAlgorithm = (): ViterbiResult => {
    const states = ["Room1", "Room2", "Room3"];
    const observationSequence = ["Light", "Dark", "Light", "Dark"];

    const pi: StateProbs = { Room1: 0.5, Room2: 0.3, Room3: 0.2 };
    const A: TransitionMatrix = {
      Room1: { Room1: 0.6, Room2: 0.3, Room3: 0.1 },
      Room2: { Room1: 0.2, Room2: 0.5, Room3: 0.3 },
      Room3: { Room1: 0.1, Room2: 0.4, Room3: 0.5 },
    };
    const B: EmissionMatrix = {
      Room1: { Light: 0.8, Dark: 0.2 },
      Room2: { Light: 0.4, Dark: 0.6 },
      Room3: { Light: 0.3, Dark: 0.7 },
    };

    const T = observationSequence.length;
    const viterbi: StateProbs[] = Array(T)
      .fill(null)
      .map(() => ({}));
    const path: { [key: string]: string | null }[] = Array(T)
      .fill(null)
      .map(() => ({}));
    const calculations: ViterbiCalculation[] = [];

    // Initialization
    const obs0 = observationSequence[0];
    states.forEach((state) => {
      viterbi[0][state] = pi[state] * B[state][obs0];
      path[0][state] = null;
      calculations.push({
        step: 0,
        state: state,
        observation: obs0,
        formula: `π(${state}) × P(${obs0}|${state})`,
        calculation: `${pi[state]} × ${B[state][obs0]}`,
        result: viterbi[0][state],
        bestPrev: "START",
      });
    });

    // Recursion
    for (let t = 1; t < T; t++) {
      const obs = observationSequence[t];
      states.forEach((state) => {
        let maxProb = -1;
        let maxState: string | null = null;
        let details: ViterbiCandidate[] = [];

        states.forEach((prevState) => {
          const prob = viterbi[t - 1][prevState] * A[prevState][state];
          details.push({
            prevState: prevState,
            calculation: `${viterbi[t - 1][prevState].toFixed(6)} × ${
              A[prevState][state]
            }`,
            result: prob,
          });
          if (prob > maxProb) {
            maxProb = prob;
            maxState = prevState;
          }
        });

        viterbi[t][state] = maxProb * B[state][obs];
        path[t][state] = maxState;
        calculations.push({
          step: t,
          state: state,
          observation: obs,
          formula: `max[v${t}(prev) × P(${state}|prev)] × P(${obs}|${state})`,
          candidates: details,
          maxProb: maxProb,
          bestPrev: maxState || "START",
          result: viterbi[t][state],
        });
      });
    }

    // Termination
    let maxProb = -1;
    let maxState: string | null = null;
    states.forEach((state) => {
      if (viterbi[T - 1][state] > maxProb) {
        maxProb = viterbi[T - 1][state];
        maxState = state;
      }
    });

    // Backtrack
    const bestPath: string[] = Array(T);
    bestPath[T - 1] = maxState || states[0];
    for (let t = T - 2; t >= 0; t--) {
      bestPath[t] = path[t + 1][bestPath[t + 1]] || states[0];
    }

    return {
      viterbi,
      path,
      bestPath,
      probability: maxProb,
      calculations,
      states,
      observationSequence,
      pi,
      A,
      B,
    };
  };

  const runAlgorithm = (type: string) => {
    let result: ForwardResult | BackwardResult | ViterbiResult;
    switch (type) {
      case "forward":
        result = forwardAlgorithm();
        break;
      case "backward":
        result = backwardAlgorithm();
        break;
      case "viterbi":
        result = viterbiAlgorithm();
        break;
      default:
        return;
    }
    setResults((prev) => ({ ...prev, [type]: result }));
    setShowTables((prev) => ({ ...prev, [type]: true }));
  };

  const ForwardTable = ({ result }: { result: ForwardResult }) => (
    <div className="space-y-6">
      <div className="bg-white rounded-xl p-6 shadow-lg">
        <h4 className="text-xl font-bold text-gray-800 mb-4 flex items-center gap-2">
          <Table2 className="text-blue-500" />
          Alpha (α) Table - Forward Probabilities
        </h4>
        <div className="overflow-x-auto">
          <table className="w-full border-collapse">
            <thead>
              <tr className="bg-gradient-to-r from-blue-500 to-blue-600 text-white">
                <th className="border border-blue-400 px-4 py-3 text-left">
                  State
                </th>
                {result.observationSequence.map((obs, t) => (
                  <th key={t} className="border border-blue-400 px-4 py-3">
                    t={t + 1}
                    <br />
                    <span className="text-sm font-normal">({obs})</span>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {result.states.map((state, idx) => (
                <tr
                  key={state}
                  className={idx % 2 === 0 ? "bg-blue-50" : "bg-white"}
                >
                  <td className="border border-gray-300 px-4 py-3 font-semibold">
                    {state}
                  </td>
                  {result.observationSequence.map((obs, t) => (
                    <td
                      key={t}
                      className="border border-gray-300 px-4 py-3 text-center font-mono text-sm"
                    >
                      {result.alpha[t][state].toFixed(6)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="bg-white rounded-xl p-6 shadow-lg">
        <h4 className="text-xl font-bold text-gray-800 mb-4 flex items-center gap-2">
          <Info className="text-blue-500" />
          Step-by-Step Calculations
        </h4>
        <div className="space-y-4">
          {result.calculations.map((calc, idx) => (
            <div
              key={idx}
              className="border-l-4 border-blue-500 pl-4 py-2 bg-blue-50 rounded-r-lg"
            >
              <div className="font-semibold text-gray-800">
                Step {calc.step + 1}, State: {calc.state}, Obs:{" "}
                {calc.observation}
              </div>
              <div className="text-sm text-gray-600 mt-1 font-mono">
                {calc.formula}
              </div>
              <div className="text-xs text-gray-500 mt-1">
                {calc.calculation}
              </div>
              {calc.intermediate && (
                <div className="text-xs text-gray-500 mt-1">
                  Sum = {calc.intermediate.toFixed(6)}
                </div>
              )}
              <div className="text-sm font-bold text-blue-600 mt-1">
                Result: {calc.result.toFixed(6)}
              </div>
            </div>
          ))}

          {/* Final Termination Step */}
          <div className="border-l-4 border-green-500 pl-4 py-2 bg-green-50 rounded-r-lg">
            <div className="font-semibold text-gray-800">
              Step {result.observationSequence.length + 1} - Termination
            </div>
            <div className="text-sm text-gray-600 mt-1 font-mono">
              P(O|λ) = Σ α<sub>{result.observationSequence.length}</sub>(s)
            </div>
            <div className="text-xs text-gray-500 mt-2">
              <div className="font-semibold mb-1">
                Sum all final state probabilities:
              </div>
              {result.states.map((state) => (
                <div key={state}>
                  α<sub>{result.observationSequence.length}</sub>({state}) ={" "}
                  {result.alpha[result.observationSequence.length - 1][
                    state
                  ].toFixed(6)}
                </div>
              ))}
              <div className="mt-2 pt-2 border-t border-gray-300">
                P(O|λ) ={" "}
                {result.states
                  .map(
                    (state) =>
                      `${result.alpha[result.observationSequence.length - 1][
                        state
                      ].toFixed(6)}`
                  )
                  .join(" + ")}
              </div>
            </div>
            <div className="text-sm font-bold text-green-600 mt-2">
              Final Probability: {result.probability.toFixed(6)}
            </div>
          </div>
        </div>
      </div>
    </div>
  );

  const BackwardTable = ({ result }: { result: BackwardResult }) => (
    <div className="space-y-6">
      <div className="bg-white rounded-xl p-6 shadow-lg">
        <h4 className="text-xl font-bold text-gray-800 mb-4 flex items-center gap-2">
          <Table2 className="text-green-500" />
          Beta (β) Table - Backward Probabilities
        </h4>
        <div className="overflow-x-auto">
          <table className="w-full border-collapse">
            <thead>
              <tr className="bg-gradient-to-r from-green-500 to-green-600 text-white">
                <th className="border border-green-400 px-4 py-3 text-left">
                  State
                </th>
                {result.observationSequence.map((obs, t) => (
                  <th key={t} className="border border-green-400 px-4 py-3">
                    t={t + 1}
                    <br />
                    <span className="text-sm font-normal">({obs})</span>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {result.states.map((state, idx) => (
                <tr
                  key={state}
                  className={idx % 2 === 0 ? "bg-green-50" : "bg-white"}
                >
                  <td className="border border-gray-300 px-4 py-3 font-semibold">
                    {state}
                  </td>
                  {result.observationSequence.map((obs, t) => (
                    <td
                      key={t}
                      className="border border-gray-300 px-4 py-3 text-center font-mono text-sm"
                    >
                      {result.beta[t][state].toFixed(6)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="bg-white rounded-xl p-6 shadow-lg">
        <h4 className="text-xl font-bold text-gray-800 mb-4 flex items-center gap-2">
          <Info className="text-green-500" />
          Step-by-Step Calculations (Backward)
        </h4>
        <div className="space-y-4">
          {result.calculations.map((calc, idx) => (
            <div
              key={idx}
              className="border-l-4 border-green-500 pl-4 py-2 bg-green-50 rounded-r-lg"
            >
              <div className="font-semibold text-gray-800">
                Step {calc.step + 1}, State: {calc.state}
                {calc.nextObservation && `, Next Obs: ${calc.nextObservation}`}
              </div>
              <div className="text-sm text-gray-600 mt-1 font-mono">
                {calc.formula}
              </div>
              {calc.calculation && (
                <div className="text-xs text-gray-500 mt-1">
                  {calc.calculation}
                </div>
              )}
              <div className="text-sm font-bold text-green-600 mt-1">
                Result: {calc.result.toFixed(6)}
              </div>
            </div>
          ))}

          {/* Final Probability Calculation */}
          <div className="border-l-4 border-blue-500 pl-4 py-2 bg-blue-50 rounded-r-lg">
            <div className="font-semibold text-gray-800">
              Final Step - Calculate P(O|λ) using first observation
            </div>
            <div className="text-sm text-gray-600 mt-1 font-mono">
              P(O|λ) = Σ [π(s) × P(O<sub>1</sub>|s) × β<sub>1</sub>(s)]
            </div>
            <div className="text-xs text-gray-500 mt-2">
              <div className="font-semibold mb-1">
                First observation: {result.observationSequence[0]}
              </div>
              {result.states.map((state) => (
                <div key={state} className="mt-1">
                  {state}: π({state}) × P({result.observationSequence[0]}|
                  {state}) × β<sub>1</sub>({state}) = {result.pi[state]} ×{" "}
                  {result.B[state][result.observationSequence[0]]} ×{" "}
                  {result.beta[0][state].toFixed(6)}={" "}
                  {(
                    result.pi[state] *
                    result.B[state][result.observationSequence[0]] *
                    result.beta[0][state]
                  ).toFixed(6)}
                </div>
              ))}
              <div className="mt-2 pt-2 border-t border-gray-300">
                P(O|λ) ={" "}
                {result.states
                  .map(
                    (state) =>
                      `${(
                        result.pi[state] *
                        result.B[state][result.observationSequence[0]] *
                        result.beta[0][state]
                      ).toFixed(6)}`
                  )
                  .join(" + ")}
              </div>
            </div>
            <div className="text-sm font-bold text-blue-600 mt-2">
              Final Probability: {result.probability.toFixed(6)}
            </div>
          </div>
        </div>
      </div>
    </div>
  );

  const ViterbiTable = ({ result }: { result: ViterbiResult }) => (
    <div className="space-y-6">
      <div className="bg-white rounded-xl p-6 shadow-lg">
        <h4 className="text-xl font-bold text-gray-800 mb-4 flex items-center gap-2">
          <Table2 className="text-purple-500" />
          Viterbi (v) Table - Maximum Probabilities
        </h4>
        <div className="overflow-x-auto">
          <table className="w-full border-collapse">
            <thead>
              <tr className="bg-gradient-to-r from-purple-500 to-purple-600 text-white">
                <th className="border border-purple-400 px-4 py-3 text-left">
                  State
                </th>
                {result.observationSequence.map((obs, t) => (
                  <th key={t} className="border border-purple-400 px-4 py-3">
                    t={t + 1}
                    <br />
                    <span className="text-sm font-normal">({obs})</span>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {result.states.map((state, idx) => (
                <tr
                  key={state}
                  className={idx % 2 === 0 ? "bg-purple-50" : "bg-white"}
                >
                  <td className="border border-gray-300 px-4 py-3 font-semibold">
                    {state}
                  </td>
                  {result.observationSequence.map((obs, t) => (
                    <td
                      key={t}
                      className="border border-gray-300 px-4 py-3 text-center font-mono text-sm"
                    >
                      {result.viterbi[t][state].toFixed(6)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="bg-white rounded-xl p-6 shadow-lg">
        <h4 className="text-xl font-bold text-gray-800 mb-4 flex items-center gap-2">
          <TrendingUp className="text-purple-500" />
          Backpointer Table
        </h4>
        <div className="overflow-x-auto">
          <table className="w-full border-collapse">
            <thead>
              <tr className="bg-gradient-to-r from-purple-500 to-purple-600 text-white">
                <th className="border border-purple-400 px-4 py-3 text-left">
                  State
                </th>
                {result.observationSequence.map((obs, t) => (
                  <th key={t} className="border border-purple-400 px-4 py-3">
                    t={t + 1}
                    <br />
                    <span className="text-sm font-normal">({obs})</span>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {result.states.map((state, idx) => (
                <tr
                  key={state}
                  className={idx % 2 === 0 ? "bg-purple-50" : "bg-white"}
                >
                  <td className="border border-gray-300 px-4 py-3 font-semibold">
                    {state}
                  </td>
                  {result.observationSequence.map((obs, t) => (
                    <td
                      key={t}
                      className="border border-gray-300 px-4 py-3 text-center font-mono text-sm"
                    >
                      {result.path[t][state] || "START"}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="bg-white rounded-xl p-6 shadow-lg">
        <h4 className="text-xl font-bold text-gray-800 mb-4 flex items-center gap-2">
          <Info className="text-purple-500" />
          Step-by-Step Calculations
        </h4>
        <div className="space-y-4">
          {result.calculations.map((calc, idx) => (
            <div
              key={idx}
              className="border-l-4 border-purple-500 pl-4 py-2 bg-purple-50 rounded-r-lg"
            >
              <div className="font-semibold text-gray-800">
                Step {calc.step + 1}, State: {calc.state}, Obs:{" "}
                {calc.observation}
              </div>
              <div className="text-sm text-gray-600 mt-1 font-mono">
                {calc.formula}
              </div>
              {calc.candidates && (
                <div className="text-xs text-gray-500 mt-2 space-y-1">
                  <div className="font-semibold">Candidates:</div>
                  {calc.candidates.map((cand, i) => (
                    <div
                      key={i}
                      className={
                        cand.prevState === calc.bestPrev
                          ? "text-purple-700 font-semibold"
                          : ""
                      }
                    >
                      From {cand.prevState}: {cand.calculation} ={" "}
                      {cand.result.toFixed(6)}
                      {cand.prevState === calc.bestPrev && " ✓ MAX"}
                    </div>
                  ))}
                </div>
              )}
              <div className="text-sm text-gray-600 mt-1">
                Best previous:{" "}
                <span className="font-bold text-purple-600">
                  {calc.bestPrev}
                </span>
              </div>
              <div className="text-sm font-bold text-purple-600 mt-1">
                Result: {calc.result.toFixed(6)}
              </div>
            </div>
          ))}

          {/* Termination and Backtracking */}
          <div className="border-l-4 border-green-500 pl-4 py-2 bg-green-50 rounded-r-lg">
            <div className="font-semibold text-gray-800">
              Step {result.observationSequence.length + 1} - Termination
            </div>
            <div className="text-sm text-gray-600 mt-1 font-mono">
              Find state with maximum probability at t=
              {result.observationSequence.length}
            </div>
            <div className="text-xs text-gray-500 mt-2">
              <div className="font-semibold mb-1">
                Final state probabilities:
              </div>
              {result.states.map((state) => (
                <div
                  key={state}
                  className={
                    result.bestPath[result.bestPath.length - 1] === state
                      ? "text-green-700 font-semibold"
                      : ""
                  }
                >
                  v<sub>{result.observationSequence.length}</sub>({state}) ={" "}
                  {result.viterbi[result.observationSequence.length - 1][
                    state
                  ].toFixed(6)}
                  {result.bestPath[result.bestPath.length - 1] === state &&
                    " ✓ MAX"}
                </div>
              ))}
            </div>
            <div className="text-sm font-bold text-green-600 mt-2">
              Best final state: {result.bestPath[result.bestPath.length - 1]}
            </div>
            <div className="text-sm font-bold text-green-600 mt-1">
              Maximum Probability: {result.probability.toExponential(6)}
            </div>
          </div>

          {/* Backtracking */}
          <div className="border-l-4 border-blue-500 pl-4 py-2 bg-blue-50 rounded-r-lg">
            <div className="font-semibold text-gray-800">
              Step {result.observationSequence.length + 2} - Backtracking
            </div>
            <div className="text-sm text-gray-600 mt-1">
              Follow the backpointers to find the most likely path
            </div>
            <div className="text-xs text-gray-500 mt-2 space-y-1">
              {result.bestPath
                .map((state, t) => (
                  <div key={t}>
                    <span className="font-semibold">t={t + 1}:</span> {state}
                    {t > 0 &&
                      ` (from backpointer of ${result.bestPath[t + 1]} at t=${
                        t + 2
                      })`}
                  </div>
                ))
                .reverse()}
            </div>
            <div className="text-sm font-bold text-blue-600 mt-2">
              Most Likely Path: {result.bestPath.join(" → ")}
            </div>
          </div>
        </div>
      </div>
    </div>
  );

  const problems = [
    {
      id: "forward",
      title: "Forward Algorithm",
      subtitle: "Weather & Activities",
      color: "blue",
      description:
        "Calculate the probability of observing a sequence using forward probabilities.",
      scenario:
        "A person's activities depend on weather. We observe: Swimming → Cooking → Gaming",
      fullProblem: {
        context:
          "A person's daily activities depend on the weather. Over 3 days, they were observed doing: Swimming, Cooking, Gaming.",
        states: ["Hot", "Cold"],
        observations: ["Swimming", "Cooking", "Gaming"],
        sequence: ["Swimming", "Cooking", "Gaming"],
        initial: { Hot: 0.6, Cold: 0.4 },
        transition: {
          Hot: { Hot: 0.7, Cold: 0.3 },
          Cold: { Hot: 0.4, Cold: 0.6 },
        },
        emission: {
          Hot: { Swimming: 0.6, Cooking: 0.3, Gaming: 0.1 },
          Cold: { Swimming: 0.1, Cooking: 0.4, Gaming: 0.5 },
        },
        question:
          "What is the probability of observing this sequence [Swimming, Cooking, Gaming]?",
      },
    },
    {
      id: "backward",
      title: "Backward Algorithm",
      subtitle: "Student Energy Levels",
      color: "green",
      description:
        "Calculate sequence probability using backward probabilities.",
      scenario:
        "Student performance depends on energy. We observe: Excellent → Average → Poor",
      fullProblem: {
        context:
          "A student's energy level affects their study performance throughout the day. Over 3 study sessions, their performance was: Excellent, Average, Poor.",
        states: ["Energetic", "Tired"],
        observations: ["Excellent", "Average", "Poor"],
        sequence: ["Excellent", "Average", "Poor"],
        initial: { Energetic: 0.5, Tired: 0.5 },
        transition: {
          Energetic: { Energetic: 0.8, Tired: 0.2 },
          Tired: { Energetic: 0.3, Tired: 0.7 },
        },
        emission: {
          Energetic: { Excellent: 0.7, Average: 0.2, Poor: 0.1 },
          Tired: { Excellent: 0.2, Average: 0.2, Poor: 0.6 },
        },
        question:
          "What is the probability of observing this sequence [Excellent, Average, Poor]?",
      },
    },
    {
      id: "viterbi",
      title: "Viterbi Algorithm",
      subtitle: "Robot Navigation",
      color: "purple",
      description: "Find the most likely sequence of hidden states.",
      scenario:
        "Robot moves through rooms. Light sensors observe: Light → Dark → Light → Dark",
      fullProblem: {
        context:
          "A robot navigates through 3 rooms. Light sensors observe Light/Dark conditions. Over 4 time steps, observations were: Light, Dark, Light, Dark.",
        states: ["Room1", "Room2", "Room3"],
        observations: ["Light", "Dark"],
        sequence: ["Light", "Dark", "Light", "Dark"],
        initial: { Room1: 0.5, Room2: 0.3, Room3: 0.2 },
        transition: {
          Room1: { Room1: 0.6, Room2: 0.3, Room3: 0.1 },
          Room2: { Room1: 0.2, Room2: 0.5, Room3: 0.3 },
          Room3: { Room1: 0.1, Room2: 0.4, Room3: 0.5 },
        },
        emission: {
          Room1: { Light: 0.8, Dark: 0.2 },
          Room2: { Light: 0.4, Dark: 0.6 },
          Room3: { Light: 0.3, Dark: 0.7 },
        },
        question:
          "What is the most likely sequence of rooms visited [Room1, Room2, Room3]?",
      },
    },
  ];

  const colorSchemes: {
    [key: string]: {
      gradient: string;
      light: string;
      border: string;
      text: string;
      hover: string;
    };
  } = {
    blue: {
      gradient: "from-blue-500 to-blue-600",
      light: "bg-blue-50",
      border: "border-blue-500",
      text: "text-blue-600",
      hover: "hover:from-blue-600 hover:to-blue-700",
    },
    green: {
      gradient: "from-green-500 to-green-600",
      light: "bg-green-50",
      border: "border-green-500",
      text: "text-green-600",
      hover: "hover:from-green-600 hover:to-green-700",
    },
    purple: {
      gradient: "from-purple-500 to-purple-600",
      light: "bg-purple-50",
      border: "border-purple-500",
      text: "text-purple-600",
      hover: "hover:from-purple-600 hover:to-purple-700",
    },
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-gray-50 to-gray-100 p-4 md:p-8">
      <div className="max-w-7xl mx-auto">
        {/* Header */}
        <div className="text-center mb-12">
          <h1 className="text-5xl md:text-6xl font-bold text-gray-800 mb-3">
            Hidden Markov Models
          </h1>
          <p className="text-xl text-gray-600 mb-6">Algorithms</p>
          <div className="flex justify-center gap-4 flex-wrap">
            <div className="px-4 py-2 bg-blue-100 text-blue-700 rounded-full text-sm font-semibold">
              Forward Algorithm
            </div>
            <div className="px-4 py-2 bg-green-100 text-green-700 rounded-full text-sm font-semibold">
              Backward Algorithm
            </div>
            <div className="px-4 py-2 bg-purple-100 text-purple-700 rounded-full text-sm font-semibold">
              Viterbi Algorithm
            </div>
          </div>
        </div>

        {/* Problems */}
        <div className="space-y-6">
          {problems.map((problem) => {
            const colors = colorSchemes[problem.color];
            return (
              <div
                key={problem.id}
                className="bg-white rounded-2xl shadow-lg overflow-hidden border border-gray-200 transition-all duration-300 hover:shadow-xl"
              >
                {/* Header */}
                <div
                  className={`bg-gradient-to-r ${colors.gradient} p-6 cursor-pointer flex justify-between items-center`}
                  onClick={() =>
                    setExpandedProblem(
                      expandedProblem === problem.id ? null : problem.id
                    )
                  }
                >
                  <div className="flex items-center gap-4">
                    <div>
                      <h2 className="text-2xl md:text-3xl font-bold text-white">
                        {problem.title}
                      </h2>
                      <p className="text-white/90 text-sm md:text-base">
                        {problem.subtitle}
                      </p>
                    </div>
                  </div>
                  <div className="text-white">
                    {expandedProblem === problem.id ? (
                      <ChevronUp size={28} />
                    ) : (
                      <ChevronDown size={28} />
                    )}
                  </div>
                </div>

                {/* Content */}
                {expandedProblem === problem.id && (
                  <div className="p-6 md:p-8 space-y-6">
                    {/* Full Problem Statement */}
                    <div className="bg-gray-50 border border-gray-300 p-6 rounded-xl">
                      <h3 className="text-xl font-bold text-gray-800 mb-4">
                        Problem Statement
                      </h3>

                      <p className="text-gray-700 mb-4">
                        {problem.fullProblem.context}
                      </p>

                      <div className="grid md:grid-cols-2 gap-4 mb-4">
                        <div>
                          <h4 className="font-semibold text-gray-800 mb-2">
                            States (Hidden):
                          </h4>
                          <div className="flex flex-wrap gap-2">
                            {problem.fullProblem.states.map((state) => (
                              <span
                                key={state}
                                className="px-3 py-1 bg-white border border-gray-300 rounded-full text-sm"
                              >
                                {state}
                              </span>
                            ))}
                          </div>
                        </div>

                        <div>
                          <h4 className="font-semibold text-gray-800 mb-2">
                            Observations (Visible):
                          </h4>
                          <div className="flex flex-wrap gap-2">
                            {problem.fullProblem.observations.map((obs) => (
                              <span
                                key={obs}
                                className="px-3 py-1 bg-white border border-gray-300 rounded-full text-sm"
                              >
                                {obs}
                              </span>
                            ))}
                          </div>
                        </div>
                      </div>

                      <div className="mb-4">
                        <h4 className="font-semibold text-gray-800 mb-2">
                          Observation Sequence:
                        </h4>
                        <div
                          className={`${colors.light} p-3 rounded-lg border ${colors.border}`}
                        >
                          <p className="font-mono text-center text-lg">
                            {problem.fullProblem.sequence.join(" → ")}
                          </p>
                        </div>
                      </div>

                      <div className="space-y-4">
                        <div>
                          <h4 className="font-semibold text-gray-800 mb-2">
                            Initial Probabilities π(s):
                          </h4>
                          <div className="bg-white border border-gray-300 rounded-lg p-4">
                            <div className="flex flex-wrap gap-4">
                              {Object.entries(problem.fullProblem.initial).map(
                                ([state, prob]) => (
                                  <div key={state} className="text-sm">
                                    <span className="font-mono">
                                      π({state}) = {prob}
                                    </span>
                                  </div>
                                )
                              )}
                            </div>
                          </div>
                        </div>

                        <div>
                          <h4 className="font-semibold text-gray-800 mb-2">
                            Transition Probabilities A (from → to):
                          </h4>
                          <div className="bg-white border border-gray-300 rounded-lg p-4 overflow-x-auto">
                            <table className="w-full text-sm">
                              <thead>
                                <tr className="border-b border-gray-300">
                                  <th className="text-left p-2">From \ To</th>
                                  {problem.fullProblem.states.map((state) => (
                                    <th key={state} className="text-center p-2">
                                      {state}
                                    </th>
                                  ))}
                                </tr>
                              </thead>
                              <tbody>
                                {problem.fullProblem.states.map((fromState) => (
                                  <tr
                                    key={fromState}
                                    className="border-b border-gray-200"
                                  >
                                    <td className="font-semibold p-2">
                                      {fromState}
                                    </td>
                                    {problem.fullProblem.states.map(
                                      (toState) => (
                                        <td
                                          key={toState}
                                          className="text-center p-2 font-mono"
                                        >
                                          {
                                            (problem.fullProblem.transition as any)[
                                              fromState
                                            ][toState]
                                          }
                                        </td>
                                      )
                                    )}
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        </div>

                        <div>
                          <h4 className="font-semibold text-gray-800 mb-2">
                            Emission Probabilities B (state → observation):
                          </h4>
                          <div className="bg-white border border-gray-300 rounded-lg p-4 overflow-x-auto">
                            <table className="w-full text-sm">
                              <thead>
                                <tr className="border-b border-gray-300">
                                  <th className="text-left p-2">State \ Obs</th>
                                  {problem.fullProblem.observations.map(
                                    (obs) => (
                                      <th key={obs} className="text-center p-2">
                                        {obs}
                                      </th>
                                    )
                                  )}
                                </tr>
                              </thead>
                              <tbody>
                                {problem.fullProblem.states.map((state) => (
                                  <tr
                                    key={state}
                                    className="border-b border-gray-200"
                                  >
                                    <td className="font-semibold p-2">
                                      {state}
                                    </td>
                                    {problem.fullProblem.observations.map(
                                      (obs) => (
                                        <td
                                          key={obs}
                                          className="text-center p-2 font-mono"
                                        >
                                          {(problem.fullProblem.emission as any)[state][
                                            obs
                                          ] || "—"}
                                        </td>
                                      )
                                    )}
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        </div>
                      </div>

                      <div
                        className={`mt-4 ${colors.light} border-l-4 ${colors.border} p-4 rounded-r-lg`}
                      >
                        <h4 className="font-semibold text-gray-800 mb-2">
                          Question:
                        </h4>
                        <p className="text-gray-700">
                          {problem.fullProblem.question}
                        </p>
                      </div>
                    </div>

                    {/* Description */}
                    <div
                      className={`${colors.light} border-l-4 ${colors.border} p-4 rounded-r-lg`}
                    >
                      <h3 className={`font-bold ${colors.text} mb-2`}>
                        About this algorithm
                      </h3>
                      <p className="text-gray-700">{problem.description}</p>
                    </div>

                    {/* Run Button */}
                    <div className="flex justify-center">
                      <button
                        onClick={() => runAlgorithm(problem.id)}
                        className={`bg-gradient-to-r ${colors.gradient} ${colors.hover} text-white px-8 py-4 rounded-xl font-bold text-lg shadow-lg transition-all duration-300 transform hover:scale-105 flex items-center gap-3`}
                      >
                        <Play size={24} />
                        Run {problem.title}
                      </button>
                    </div>

                    {/* Results */}
                    {results[problem.id] && (
                      <div className="space-y-6">
                        {/* Final Answer */}
                        <div
                          className={`bg-gradient-to-r ${colors.gradient} p-6 rounded-xl text-white shadow-lg`}
                        >
                          <h3 className="text-2xl font-bold mb-4">
                            Final Result
                          </h3>
                          {problem.id === "viterbi" ? (
                            <div className="space-y-3">
                              <div>
                                <p className="text-white/90 mb-2">
                                  Most Likely Path:
                                </p>
                                <div className="bg-white/20 backdrop-blur-sm p-4 rounded-lg">
                                  <p className="text-2xl font-mono font-bold text-center">
                                    {results[problem.id].bestPath.join(" → ")}
                                  </p>
                                </div>
                              </div>
                              <div>
                                <p className="text-white/90 mb-2">
                                  Maximum Probability:
                                </p>
                                <div className="bg-white/20 backdrop-blur-sm p-4 rounded-lg">
                                  <p className="text-3xl font-mono font-bold text-center">
                                    {results[
                                      problem.id
                                    ].probability.toExponential(4)}
                                  </p>
                                </div>
                              </div>
                            </div>
                          ) : (
                            <div>
                              <p className="text-white/90 mb-2">
                                P(Observation Sequence | λ):
                              </p>
                              <div className="bg-white/20 backdrop-blur-sm p-4 rounded-lg">
                                <p className="text-3xl font-mono font-bold text-center">
                                  {results[problem.id].probability.toFixed(6)}
                                </p>
                                <p className="text-center text-white/80 text-sm mt-2">
                                  (
                                  {(
                                    results[problem.id].probability * 100
                                  ).toFixed(4)}
                                  %)
                                </p>
                              </div>
                            </div>
                          )}
                        </div>

                        {/* Tables Toggle */}
                        <div className="flex justify-center">
                          <button
                            onClick={() =>
                              setShowTables((prev) => ({
                                ...prev,
                                [problem.id]: !prev[problem.id],
                              }))
                            }
                            className={`bg-white border-2 ${colors.border} ${colors.text} px-6 py-3 rounded-lg font-semibold transition-all duration-300 hover:shadow-lg flex items-center gap-2`}
                          >
                            <Table2 size={20} />
                            {showTables[problem.id] ? "Hide" : "Show"} Detailed
                            Tables & Calculations
                          </button>
                        </div>

                        {/* Detailed Tables */}
                        {showTables[problem.id] && (
                          <div className="border-t-4 border-gray-200 pt-6">
                            {problem.id === "forward" && (
                              <ForwardTable result={results[problem.id]} />
                            )}
                            {problem.id === "backward" && (
                              <BackwardTable result={results[problem.id]} />
                            )}
                            {problem.id === "viterbi" && (
                              <ViterbiTable result={results[problem.id]} />
                            )}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                )}
              </div>
            );
          })}
        </div>

        {/* Footer */}
        <div className="mt-12 text-center text-gray-600"></div>
      </div>
    </div>
  );
};

export default HMMProblems;