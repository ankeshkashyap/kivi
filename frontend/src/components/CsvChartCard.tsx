import { useMemo, useState } from 'react';
import { useTheme } from '../hooks/useTheme';
import {
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
  BarChart3,
  ChevronDown,
  ChevronRight,
  Code2,
  Database,
  Table as TableIcon,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { AnalyticalRow, ChartSpec, CsvQueryResponse } from '../types/api';

const DARK_SERIES_COLORS = [
  '#1AE1E8',
  '#F25C2A',
  '#A8E6EA',
  '#67A7AC',
  '#C4F9FB',
] as const;

const LIGHT_SERIES_COLORS = [
  '#0A7A82',
  '#D9481A',
  '#181A1D',
  '#0E9AA4',
  '#4B5058',
] as const;

interface TooltipPayloadEntry {
  name?: string | number;
  value?: string | number;
  color?: string;
}

interface KiviTooltipProps {
  active?: boolean;
  label?: string | number;
  payload?: ReadonlyArray<TooltipPayloadEntry>;
}

function KiviChartTooltip({
  active,
  label,
  payload,
  seriesColors,
}: KiviTooltipProps & { seriesColors: readonly string[] }) {
  if (!active || !payload || payload.length === 0) {
    return null;
  }

  return (
    <div className="rounded-[var(--control-radius)] border border-[var(--color-border-strong)] surface-smoked-glass px-3 py-2 text-xs shadow-lg">
      {label !== undefined && label !== '' && (
        <p className="mb-1.5 border-b border-[var(--color-border)] pb-1 font-mono text-[11px] font-medium text-[var(--color-ink-display)]">
          {String(label)}
        </p>
      )}
      <div className="space-y-1">
        {payload.map((entry, idx) => (
          <div
            key={`${String(entry.name)}-${idx}`}
            className="flex items-center justify-between gap-4 font-mono text-[11px]"
          >
            <span className="flex items-center gap-1.5 text-[var(--color-ink-primary)]">
              <span
                className="h-2 w-2 rounded-[1px] shrink-0"
                style={{
                  backgroundColor:
                    entry.color || seriesColors[idx % seriesColors.length],
                }}
              />
              <span>{String(entry.name ?? 'value')}</span>
            </span>
            <span className="font-medium text-[var(--color-ink-display)]">
              {typeof entry.value === 'number'
                ? entry.value.toLocaleString()
                : String(entry.value ?? '—')}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

function formatCellValue(value: unknown): string {
  if (value === null || value === undefined) return '—';
  if (typeof value === 'number') {
    return Number.isInteger(value)
      ? value.toLocaleString()
      : value.toLocaleString(undefined, { maximumFractionDigits: 4 });
  }
  if (typeof value === 'boolean') return value ? 'true' : 'false';
  if (typeof value === 'string') return value;
  if (Array.isArray(value)) {
    return value
      .map((item) => {
        if (item && typeof item === 'object' && 'value' in item && 'count' in item) {
          const v = (item as { value?: unknown; count?: unknown }).value;
          const c = (item as { value?: unknown; count?: unknown }).count;
          return `${String(v)} (${String(c)})`;
        }
        return JSON.stringify(item);
      })
      .join(', ');
  }
  if (typeof value === 'object') {
    return JSON.stringify(value);
  }
  return String(value);
}

function canRenderVisualChart(chart: ChartSpec | null): chart is ChartSpec {
  if (!chart) return false;
  if (
    chart.chart_type !== 'bar' &&
    chart.chart_type !== 'line' &&
    chart.chart_type !== 'pie'
  ) {
    return false;
  }
  return chart.data.length > 0 && chart.y_keys.length > 0 && Boolean(chart.x_key);
}

interface CsvChartCardProps {
  result: CsvQueryResponse;
  datasetName?: string;
}

export function CsvChartCard({ result, datasetName }: CsvChartCardProps) {
  const { theme } = useTheme();
  const isLight = theme === 'light';
  const seriesColors = isLight ? LIGHT_SERIES_COLORS : DARK_SERIES_COLORS;
  const gridStroke = isLight ? 'rgba(24, 26, 29, 0.10)' : 'rgba(103, 167, 172, 0.16)';
  const axisStroke = isLight ? 'rgba(24, 26, 29, 0.22)' : 'rgba(103, 167, 172, 0.28)';
  const axisText = isLight ? '#4B5058' : '#67A7AC';
  const cursorFill = isLight ? 'rgba(10, 122, 130, 0.08)' : 'rgba(26, 225, 232, 0.06)';
  const activeDotColor = isLight ? '#D9481A' : '#F25C2A';
  const pieStroke = isLight ? '#FAF7F1' : '#0A0B0C';

  const hasVisualChart = canRenderVisualChart(result.chart);
  const [viewMode, setViewMode] = useState<'chart' | 'table'>(() =>
    hasVisualChart ? 'chart' : 'table',
  );
  const [planOpen, setPlanOpen] = useState(false);
  const [sortCol, setSortCol] = useState<string | null>(null);
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('desc');

  const summaryEntries = useMemo(
    () => Object.entries(result.summary_metrics ?? {}),
    [result.summary_metrics],
  );

  const sortedRows = useMemo<AnalyticalRow[]>(() => {
    if (!sortCol) return result.rows;
    const copy = [...result.rows];
    copy.sort((a, b) => {
      const av = a[sortCol];
      const bv = b[sortCol];
      if (av === bv) return 0;
      if (av === null || av === undefined) return 1;
      if (bv === null || bv === undefined) return -1;
      if (typeof av === 'number' && typeof bv === 'number') {
        return sortDir === 'asc' ? av - bv : bv - av;
      }
      const cmp = String(av).localeCompare(String(bv));
      return sortDir === 'asc' ? cmp : -cmp;
    });
    return copy;
  }, [result.rows, sortCol, sortDir]);

  const handleSort = (col: string) => {
    if (sortCol === col) {
      setSortDir((prev) => (prev === 'asc' ? 'desc' : 'asc'));
    } else {
      setSortCol(col);
      setSortDir('desc');
    }
  };

  const chart = result.chart;

  return (
    <div className="rounded-[var(--panel-radius)] border border-[var(--color-border)] bg-[var(--color-bg-canvas)]/75 overflow-hidden">
      {/* Card Header */}
      <div className="px-3.5 py-2.5 border-b border-[var(--color-border)] flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <span className="shrink-0 rounded-[2px] border border-[var(--color-border-strong)] bg-[var(--color-bg-elevated)] px-1.5 py-0.5 font-mono text-[10px] uppercase text-[var(--color-cyan)]">
            CSV
          </span>
          <h4 className="truncate text-xs font-medium text-[var(--color-ink-display)]">
            {chart?.title || `${result.plan.operation.replace('_', ' ')}`}
          </h4>
          {datasetName && (
            <span className="hidden sm:inline truncate max-w-[160px] font-mono text-[10px] text-[var(--color-ink-secondary)]">
              · {datasetName}
            </span>
          )}
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <span className="font-mono text-[10px] text-[var(--color-ink-secondary)]">
            {result.row_count} {result.row_count === 1 ? 'row' : 'rows'}
          </span>

          {hasVisualChart && (
            <div className="inline-flex rounded-[var(--control-radius)] border border-[var(--color-border)] p-0.5 bg-[var(--color-bg-surface)]">
              <button
                type="button"
                onClick={() => setViewMode('chart')}
                className={`inline-flex items-center gap-1 rounded-[2px] px-2 py-0.5 font-mono text-[10px] transition-colors duration-150 ${
                  viewMode === 'chart'
                    ? 'bg-[var(--color-bg-subtle)] text-[var(--color-cyan)]'
                    : 'text-[var(--color-ink-secondary)] hover:text-[var(--color-ink-display)]'
                }`}
              >
                <BarChart3 className="h-3 w-3" strokeWidth={1.5} />
                <span>Chart</span>
              </button>
              <button
                type="button"
                onClick={() => setViewMode('table')}
                className={`inline-flex items-center gap-1 rounded-[2px] px-2 py-0.5 font-mono text-[10px] transition-colors duration-150 ${
                  viewMode === 'table'
                    ? 'bg-[var(--color-bg-subtle)] text-[var(--color-cyan)]'
                    : 'text-[var(--color-ink-secondary)] hover:text-[var(--color-ink-display)]'
                }`}
              >
                <TableIcon className="h-3 w-3" strokeWidth={1.5} />
                <span>Table</span>
              </button>
            </div>
          )}
        </div>
      </div>

      {/* Scalar / Summary KPI Metrics Strip */}
      {summaryEntries.length > 0 && (
        <div className="grid grid-cols-2 sm:grid-cols-3 gap-2 border-b border-[var(--color-border)] px-3.5 py-2.5 bg-[var(--color-bg-surface)]/65">
          {summaryEntries.map(([metricKey, metricVal]) => (
            <div
              key={metricKey}
              className="rounded-[var(--control-radius)] border border-[var(--color-border)] bg-[var(--color-bg-canvas)]/80 px-2.5 py-1.5"
            >
              <p className="truncate font-mono text-[10px] uppercase tracking-wide text-[var(--color-ink-secondary)]">
                {metricKey}
              </p>
              <p className="mt-0.5 truncate font-mono text-sm font-medium text-[var(--color-ink-display)]">
                {formatCellValue(metricVal)}
              </p>
            </div>
          ))}
        </div>
      )}

      {/* Visualization or Data Table Body */}
      <div className="p-3.5">
        {result.rows.length === 0 ? (
          <div className="py-6 text-center font-mono text-xs text-[var(--color-ink-secondary)]">
            No rows matched this analytical query.
          </div>
        ) : viewMode === 'chart' && hasVisualChart && chart ? (
          <div className="space-y-3">
            <div className="w-full h-[260px] min-w-0">
              <ResponsiveContainer width="100%" height="100%">
                {chart.chart_type === 'bar' ? (
                  <BarChart
                    data={chart.data}
                    margin={{ top: 8, right: 12, left: 0, bottom: 8 }}
                  >
                    <CartesianGrid stroke={gridStroke} strokeDasharray="3 3" vertical={false} />
                    <XAxis
                      dataKey={chart.x_key}
                      stroke={axisStroke}
                      tick={{ fill: axisText, fontSize: 11 }}
                      tickLine={false}
                    />
                    <YAxis
                      stroke={axisStroke}
                      tick={{ fill: axisText, fontSize: 11 }}
                      tickLine={false}
                      width={52}
                    />
                    <Tooltip
                      cursor={{ fill: cursorFill }}
                      content={<KiviChartTooltip seriesColors={seriesColors} />}
                    />
                    {chart.y_keys.map((yKey, idx) => (
                      <Bar
                        key={yKey}
                        dataKey={yKey}
                        fill={seriesColors[idx % seriesColors.length]}
                        radius={[2, 2, 0, 0]}
                      />
                    ))}
                  </BarChart>
                ) : chart.chart_type === 'line' ? (
                  <LineChart
                    data={chart.data}
                    margin={{ top: 8, right: 12, left: 0, bottom: 8 }}
                  >
                    <CartesianGrid stroke={gridStroke} strokeDasharray="3 3" vertical={false} />
                    <XAxis
                      dataKey={chart.x_key}
                      stroke={axisStroke}
                      tick={{ fill: axisText, fontSize: 11 }}
                      tickLine={false}
                    />
                    <YAxis
                      stroke={axisStroke}
                      tick={{ fill: axisText, fontSize: 11 }}
                      tickLine={false}
                      width={52}
                    />
                    <Tooltip content={<KiviChartTooltip seriesColors={seriesColors} />} />
                    {chart.y_keys.map((yKey, idx) => {
                      const strokeColor =
                        seriesColors[idx % seriesColors.length];
                      return (
                        <Line
                          key={yKey}
                          type="monotone"
                          dataKey={yKey}
                          stroke={strokeColor}
                          strokeWidth={2}
                          dot={{ r: 3, fill: strokeColor, strokeWidth: 0 }}
                          activeDot={{ r: 5, fill: activeDotColor, strokeWidth: 0 }}
                        />
                      );
                    })}
                  </LineChart>
                ) : (
                  <PieChart>
                    <Tooltip content={<KiviChartTooltip seriesColors={seriesColors} />} />
                    <Pie
                      data={chart.data}
                      dataKey={chart.y_keys[0]}
                      nameKey={chart.x_key}
                      cx="50%"
                      cy="50%"
                      innerRadius={48}
                      outerRadius={92}
                      paddingAngle={2}
                      stroke={pieStroke}
                      strokeWidth={1.5}
                    >
                      {chart.data.map((_, idx) => (
                        <Cell
                          key={`slice-${idx}`}
                          fill={seriesColors[idx % seriesColors.length]}
                        />
                      ))}
                    </Pie>
                  </PieChart>
                )}
              </ResponsiveContainer>
            </div>

            {chart.chart_type === 'pie' && (
              <div className="flex flex-wrap gap-2 border-t border-[var(--color-border)] pt-2">
                {chart.data.slice(0, 12).map((row, idx) => (
                  <span
                    key={`legend-${idx}`}
                    className="inline-flex items-center gap-1.5 font-mono text-[10px] text-[var(--color-ink-primary)]"
                  >
                    <span
                      className="h-2 w-2 rounded-[1px]"
                      style={{
                        backgroundColor:
                          seriesColors[idx % seriesColors.length],
                      }}
                    />
                    <span>{formatCellValue(row[chart.x_key])}</span>
                  </span>
                ))}
              </div>
            )}
          </div>
        ) : (
          <div className="max-h-64 overflow-auto rounded-[var(--control-radius)] border border-[var(--color-border)]">
            <table className="w-full border-collapse text-left text-xs">
              <thead className="sticky top-0 border-b border-[var(--color-border)] bg-[var(--color-bg-surface)] font-mono text-[10px] uppercase tracking-wider text-[var(--color-ink-display)]">
                <tr>
                  {result.columns.map((col) => {
                    const isSorted = sortCol === col;
                    return (
                      <th key={col} className="px-3 py-2 font-medium whitespace-nowrap">
                        <button
                          type="button"
                          onClick={() => handleSort(col)}
                          className="inline-flex items-center gap-1 hover:text-[var(--color-cyan)] transition-colors duration-150"
                        >
                          <span>{col}</span>
                          {isSorted ? (
                            sortDir === 'asc' ? (
                              <ArrowUp className="h-3 w-3 text-[var(--color-accent)]" />
                            ) : (
                              <ArrowDown className="h-3 w-3 text-[var(--color-accent)]" />
                            )
                          ) : (
                            <ArrowUpDown className="h-3 w-3 opacity-45" />
                          )}
                        </button>
                      </th>
                    );
                  })}
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--color-border)]">
                {sortedRows.map((row, rIdx) => (
                  <tr
                    key={rIdx}
                    className="hover:bg-[var(--color-bg-elevated)]/60 transition-colors duration-150"
                  >
                    {result.columns.map((col) => (
                      <td
                        key={col}
                        className="px-3 py-1.5 font-mono text-[11px] text-[var(--color-ink-primary)] whitespace-nowrap"
                      >
                        {formatCellValue(row[col])}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Collapsible Computed Data & Query Plan Audit Drawer */}
      <div className="border-t border-[var(--color-border)]">
        <button
          type="button"
          onClick={() => setPlanOpen((prev) => !prev)}
          aria-expanded={planOpen}
          className="w-full px-3.5 py-2 flex items-center justify-between text-left font-mono text-[11px] text-[var(--color-ink-secondary)] hover:text-[var(--color-cyan)] transition-colors duration-150"
        >
          <span className="inline-flex items-center gap-1.5">
            <Code2 className="h-3.5 w-3.5 text-[var(--color-cyan)]" strokeWidth={1.5} />
            <span>Computed Data &amp; Query Plan</span>
          </span>
          {planOpen ? (
            <ChevronDown className="h-3.5 w-3.5" strokeWidth={1.5} />
          ) : (
            <ChevronRight className="h-3.5 w-3.5" strokeWidth={1.5} />
          )}
        </button>

        {planOpen && (
          <div className="border-t border-[var(--color-border)] bg-[var(--color-bg-surface)]/80 p-3.5 space-y-2.5">
            <div className="flex flex-wrap items-center gap-2 font-mono text-[10px] text-[var(--color-ink-secondary)]">
              <span className="inline-flex items-center gap-1 rounded-[2px] border border-[var(--color-border)] px-1.5 py-0.5 text-[var(--color-cyan)]">
                <Database className="h-3 w-3" strokeWidth={1.5} />
                <span>op: {result.plan.operation}</span>
              </span>
              <span>columns: {result.columns.join(', ') || 'none'}</span>
              <span>limit: {result.plan.limit}</span>
            </div>
            <pre className="max-h-56 overflow-auto rounded-[var(--control-radius)] border border-[var(--color-border)] bg-[var(--color-bg-canvas)] p-2.5 font-mono text-[10px] leading-relaxed text-[var(--color-ink-primary)]">
              {JSON.stringify(
                {
                  plan: result.plan,
                  computed_rows: result.rows.slice(0, 25),
                  truncated_preview: result.rows.length > 25,
                },
                null,
                2,
              )}
            </pre>
          </div>
        )}
      </div>
    </div>
  );
}
