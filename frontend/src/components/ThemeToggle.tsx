import { Moon, Sun } from 'lucide-react';
import { useTheme } from '../hooks/useTheme';

interface ThemeToggleProps {
  className?: string;
}

export function ThemeToggle({ className = '' }: ThemeToggleProps) {
  const { theme, toggleTheme } = useTheme();
  const isLight = theme === 'light';

  return (
    <button
      type="button"
      onClick={toggleTheme}
      aria-label={isLight ? 'Switch to Dark Obsidian theme' : 'Switch to Archival Paper light theme'}
      title={isLight ? 'Switch to dark mode' : 'Switch to light mode'}
      className={`inline-flex items-center justify-center rounded-lg border border-[var(--color-border)] bg-transparent hover:border-[var(--color-border-strong)] p-1.5 text-[var(--color-ink-secondary)] hover:text-[var(--color-ink-display)] transition-colors duration-150 ${className}`}
    >
      {isLight ? (
        <Moon className="h-3.5 w-3.5" strokeWidth={1.5} />
      ) : (
        <Sun className="h-3.5 w-3.5" strokeWidth={1.5} />
      )}
    </button>
  );
}
