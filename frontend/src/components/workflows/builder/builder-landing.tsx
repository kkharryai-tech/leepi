/**
 * Workflow landing page — hero, AI bar, unified template catalog.
 *
 * All cards use the same click behavior: card → RunPanel → generateAndRun → results.
 *
 * Sidebar ("My Creations") is handled by WorkflowBuilder parent.
 * Data fetching is consolidated in the parent's single useEffect.
 */
'use client'

import { useCallback, useEffect, useMemo, useState } from 'react'
import {
    FileText,
    BookOpen,
    GraduationCap,
    Sparkles,
    Image,
    Mic,
    TableProperties,
    Presentation,
    ClipboardList,
    Briefcase,
    Scale,
    UserCheck,
    HelpCircle,
    GitCompareArrows,
    ArrowRight,
    Layers,
    CircleHelp,
    Columns3,
    Bug,
    ListChecks,
    Wallet,
    CalendarClock,
    Bot,
} from 'lucide-react'
import { cn } from '@/lib/utils'
import { trackEvent } from '@/lib/analytics'
import { WORKFLOW_TEMPLATES, HIDDEN_WORKFLOWS, NANO_APP_TYPES, type CatalogTab, type NanoAppType } from './types'
import { useWorkflowBuilderStore, type RunConfig } from '@/stores/workflow-builder-store'
import { useWorkflowVerticalsQuery } from '@/hooks/queries/use-workflows'
import { useDocumentsQuery } from '@/hooks/queries/use-documents-queries'
import { ChatInput } from '@/components/chat/chat-input'
import { DocumentSelectorModal } from '@/components/chat/document-selector-modal'
import { InlineDropzone } from '@/components/chat/inline-dropzone'
import { useFileAttachment } from '@/hooks/use-file-attachment'
import { StudioRenameBanner } from './studio-rename-banner'
import { agentApi, type AgentInfo } from '@/lib/agent-api'

/** Convert snake_case workflow name to Title Case display name. */
function toDisplayName(name: string): string {
    return name.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase())
}

/** Icon lookup by template icon string → React component. */
const ICON_MAP: Record<string, React.ElementType> = {
    'file-text': FileText,
    'table-properties': TableProperties,
    'presentation': Presentation,
    'git-compare-arrows': GitCompareArrows,
    'clipboard-list': ClipboardList,
    'briefcase': Briefcase,
    'scale': Scale,
    'graduation-cap': GraduationCap,
    'layers': Layers,
    'circle-help': CircleHelp,
    'user-check': UserCheck,
    'help-circle': HelpCircle,
    'book-open': BookOpen,
    'image': Image,
    'mic': Mic,
    'columns-3': Columns3,
    'bug': Bug,
    'list-checks': ListChecks,
    'wallet': Wallet,
    'calendar-clock': CalendarClock,
}

/** Fallback icon per category (used when template has no icon field). */
const CATEGORY_ICONS: Record<string, React.ElementType> = {
    legal: Scale,
    research: BookOpen,
    student: GraduationCap,
    custom: Sparkles,
}

const CATEGORY_COLORS: Record<string, { color: string; soft: string }> = {
    legal: { color: '#3b82f6', soft: 'rgba(59,130,246,0.08)' },
    research: { color: '#8b5cf6', soft: 'rgba(139,92,246,0.08)' },
    student: { color: '#ff8b5c', soft: 'rgba(255,139,92,0.10)' },
    custom: { color: '#ff6b35', soft: 'rgba(255,107,53,0.10)' },
}

/** Category display labels. */
const CATEGORY_LABELS: Record<string, string> = {
    legal: 'Legal',
    research: 'Research',
    student: 'Student',
    custom: 'General',
}

/** Unified catalog item — either a frontend template or a backend pre-built workflow. */
interface CardItem {
    name: string
    displayName: string
    description: string
    category: string
    popular?: boolean
    /** Lucide icon string from template. */
    icon?: string
    /** RunConfig to pass to startRun on click. */
    runConfig: RunConfig
}

export function BuilderLanding() {
    const { startRun, startAgent, generateAndRun, generateAndRunState } = useWorkflowBuilderStore()
    const { data: verticals = [] } = useWorkflowVerticalsQuery()
    const { data: documents = [] } = useDocumentsQuery()
    const [activeTab, setActiveTab] = useState<CatalogTab>('nanoApps')
    const [agents, setAgents] = useState<AgentInfo[]>([])

    // Fetch agent list every time the Agents tab is activated
    useEffect(() => {
        if (activeTab === 'agents') {
            agentApi.list().then(setAgents).catch(() => {/* agent-service may not be running locally */})
        }
    // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [activeTab])

    // State lifted from deleted WorkflowAiBar
    const [prompt, setPrompt] = useState('')
    const [selectedDocIds, setSelectedDocIds] = useState<string[]>([])
    const [docSelectorOpen, setDocSelectorOpen] = useState(false)

    const {
        attachments, addFiles, addUrl, removeAttachment,
        clearAttachments, attachedDocumentIds,
    } = useFileAttachment()

    // Auto-select uploaded docs as workflow sources (mirrors Chat pattern)
    useEffect(() => {
        if (attachedDocumentIds.length > 0) {
            setSelectedDocIds(prev => {
                const newIds = attachedDocumentIds.filter(id => !prev.includes(id))
                return newIds.length > 0 ? [...prev, ...newIds] : prev
            })
        }
    }, [attachedDocumentIds])

    const availableDocs = useMemo(
        () => documents.filter((d) => d.status === 'completed').map((d) => ({ id: d.id, title: d.title })),
        [documents],
    )

    const isGenerating = generateAndRunState.phase === 'generating' || generateAndRunState.phase === 'running'

    const handleGenerateAndRun = useCallback((message: string) => {
        const docIds = selectedDocIds.length > 0
            ? selectedDocIds
            : availableDocs.map((d) => d.id)
        setPrompt('')
        clearAttachments()
        generateAndRun(message, docIds)
    }, [selectedDocIds, availableDocs, generateAndRun, clearAttachments])

    // Build unified card list: templates first, then pre-built (deduped, hidden filtered)
    const cardItems = useMemo(() => {
        const items: CardItem[] = []
        const seen = new Set<string>()

        // Add frontend templates
        for (const t of WORKFLOW_TEMPLATES) {
            seen.add(t.name)
            items.push({
                name: t.name,
                displayName: t.displayName,
                description: t.description,
                category: t.category,
                popular: t.popular,
                icon: t.icon,
                runConfig: {
                    prompt: t.prompt,
                    displayName: t.displayName,
                    description: t.description,
                    definition: t.definition,
                },
            })
        }

        // Add backend pre-built workflows (skip hidden + already-templated)
        for (const { vertical, workflows } of verticals) {
            for (const wf of workflows) {
                if (HIDDEN_WORKFLOWS.has(wf.name)) continue
                if (seen.has(wf.name)) continue
                seen.add(wf.name)
                items.push({
                    name: wf.name,
                    displayName: toDisplayName(wf.name),
                    description: wf.description,
                    category: vertical,
                    runConfig: {
                        prompt: `${toDisplayName(wf.name)}: ${wf.description}`,
                        displayName: toDisplayName(wf.name),
                        description: wf.description,
                    },
                })
            }
        }

        return items
    }, [verticals])

    return (
        <InlineDropzone onDrop={addFiles} disabled={isGenerating}>
        <div className="flex-1 overflow-y-auto flex flex-col items-center bg-muted/30">
            <StudioRenameBanner />

            <div className="w-full max-w-3xl mx-auto px-3 py-3 sm:px-6 sm:py-8">
            {/* Hero — compact */}
            <div className="mb-2 sm:mb-5">
                <h1 className="text-lg sm:text-2xl font-bold text-foreground tracking-tight">
                    AI{' '}
                    <span className="bg-gradient-to-r from-primary via-peach-300 to-lavender-300 bg-clip-text text-transparent">
                        Studio
                    </span>
                </h1>
                <p className="text-xs sm:text-sm text-muted-foreground mt-1">
                    Upload a document, pick an app type, or run an AI agent.
                </p>
            </div>

            {/* AI bar */}
            <div className="w-full" data-testid="workflow-ai-bar">
                <ChatInput
                    variant="studio"
                    value={prompt}
                    onChange={setPrompt}
                    onSend={handleGenerateAndRun}
                    disabled={isGenerating}
                    submitButtonText="Generate & Run"
                    submitButtonLoadingText="Generating..."
                    attachmentProps={{
                        attachments,
                        onFilesSelected: addFiles,
                        onUrlSubmitted: addUrl,
                        onRemoveAttachment: removeAttachment,
                        onOpenDocSelector: () => setDocSelectorOpen(true),
                        librarySourceCount: availableDocs.length,
                        selectedSourceCount: selectedDocIds.length,
                    }}
                />
            </div>

            {/* Document Selector Modal */}
            <DocumentSelectorModal
                open={docSelectorOpen}
                onOpenChange={setDocSelectorOpen}
                onConfirm={(ids) => setSelectedDocIds(ids)}
                initialSelectedIds={selectedDocIds}
            />

            {/* Tabs: Agents | NanoApps */}
            <div className="w-full mt-3 sm:mt-6 mb-3">
                <div className="flex gap-1.5">
                    <button
                        onClick={() => setActiveTab('agents')}
                        className={cn(
                            'flex-1 sm:flex-none px-4 py-2 rounded-lg text-xs font-semibold transition-all flex items-center justify-center sm:justify-start gap-1.5',
                            activeTab === 'agents'
                                ? 'bg-primary text-white shadow-sm'
                                : 'bg-muted text-muted-foreground hover:bg-muted/80 hover:text-foreground'
                        )}
                        data-testid="tab-agents"
                    >
                        <Bot size={12} />
                        Agents
                        <span className="text-[9px] px-1.5 py-0.5 rounded-full bg-primary/20 text-primary font-semibold uppercase">
                            New
                        </span>
                    </button>
                    <button
                        onClick={() => setActiveTab('nanoApps')}
                        className={cn(
                            'flex-1 sm:flex-none px-4 py-2 rounded-lg text-xs font-semibold transition-all flex items-center justify-center sm:justify-start gap-1.5',
                            activeTab === 'nanoApps'
                                ? 'bg-primary text-white shadow-sm'
                                : 'bg-muted text-muted-foreground hover:bg-muted/80 hover:text-foreground'
                        )}
                        data-testid="tab-nano-apps"
                    >
                        <Sparkles size={12} />
                        NanoApps
                    </button>
                </div>
            </div>

            {/* Agents grid */}
            {activeTab === 'agents' && (
                <div className="w-full mb-8">
                    {agents.length === 0 ? (
                        <div className="text-center py-12 text-muted-foreground text-sm">
                            <Bot size={32} className="mx-auto mb-3 opacity-30" />
                            <p>No agents available right now.</p>
                            <p className="text-xs mt-1 opacity-70">Make sure the agent service is running.</p>
                        </div>
                    ) : (
                        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3 sm:gap-4">
                            {agents.map((agent) => (
                                <AgentCard
                                    key={agent.slug}
                                    agent={agent}
                                    onClick={() => {
                                        trackEvent('studio_agent_selected', { slug: agent.slug })
                                        startAgent(agent)
                                    }}
                                />
                            ))}
                        </div>
                    )}
                </div>
            )}

            {/* NanoApps grid */}
            {activeTab === 'nanoApps' && (
                <div className="w-full mb-8">
                    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3 sm:gap-4">
                        {NANO_APP_TYPES.map((app) => (
                            <NanoAppCard
                                key={app.id}
                                app={app}
                                onClick={() => {
                                    trackEvent('studio_nano_app_selected', { appType: app.id })
                                    startRun({
                                        prompt: app.prompt,
                                        displayName: app.name,
                                        description: app.description,
                                    })
                                }}
                            />
                        ))}
                    </div>
                </div>
            )}


            </div>
        </div>
        </InlineDropzone>
    )
}

/* ──────────────────── Agent Card ──────────────────── */

function AgentCard({ agent, onClick }: { agent: AgentInfo; onClick: () => void }) {
    return (
        <button
            onClick={onClick}
            className="group p-4 sm:p-5 rounded-2xl border border-border bg-card text-left
                       shadow-sm transition-all duration-200 hover:border-primary hover-lift
                       relative overflow-hidden focus:outline-none focus:ring-2 focus:ring-primary/30"
            data-testid={`agent-card-${agent.slug}`}
        >
            <div className="absolute top-0 left-0 bottom-0 w-[3px] bg-primary/0 group-hover:bg-primary transition-colors" />
            <div className="flex items-center gap-3.5">
                <div className="w-9 h-9 sm:w-10 sm:h-10 rounded-lg flex items-center justify-center shrink-0 bg-primary/10 transition-colors">
                    <Presentation size={18} className="text-primary transition-colors" />
                </div>
                <div className="min-w-0">
                    <div className="text-sm font-medium text-foreground leading-tight truncate">{agent.displayName}</div>
                    <div className="text-xs text-muted-foreground mt-0.5 truncate">{agent.description}</div>
                </div>
            </div>
            <div className="mt-3 flex items-center justify-between">
                <span className="text-[10px] font-medium px-2 py-0.5 rounded-full bg-primary/10 text-primary capitalize">
                    {agent.category}
                </span>
                <ArrowRight size={14} className="text-muted-foreground opacity-0 group-hover:opacity-60 transition-opacity" />
            </div>
        </button>
    )
}

/* ──────────────────── Unified Workflow Card ──────────────────── */

function WorkflowCard({ item, onClick }: { item: CardItem; onClick: () => void }) {
    const colors = CATEGORY_COLORS[item.category] ?? CATEGORY_COLORS.custom
    const IconComp = (item.icon && ICON_MAP[item.icon]) || CATEGORY_ICONS[item.category] || Sparkles
    const categoryLabel = CATEGORY_LABELS[item.category] ?? 'General'

    return (
        <button
            onClick={onClick}
            className="group p-4 sm:p-5 rounded-2xl border border-border bg-card text-left
                       shadow-sm transition-all duration-200 hover:border-primary hover-lift
                       relative overflow-hidden"
            data-testid={`workflow-card-${item.name}`}
        >
            {/* Left color accent bar */}
            <div
                className="absolute top-0 left-0 bottom-0 w-[3px] rounded-l-2xl opacity-20
                           group-hover:opacity-100 transition-opacity duration-200"
                style={{ background: colors.color }}
            />
            {item.popular && (
                <span className="absolute top-3 right-3 text-[10px] font-semibold uppercase tracking-wide
                               px-2 py-0.5 rounded-md bg-green-50 dark:bg-green-500/10 text-green-700 dark:text-green-400"
                      data-testid="popular-badge"
                >
                    Popular
                </span>
            )}
            <div
                className="w-9 h-9 sm:w-10 sm:h-10 rounded-lg flex items-center justify-center mb-3"
                style={{ background: colors.soft }}
            >
                <IconComp size={18} style={{ color: colors.color }} />
            </div>
            <h3 className="text-[15px] font-semibold text-foreground mb-1">{item.displayName}</h3>
            <p className="text-xs text-muted-foreground leading-relaxed mb-3">{item.description}</p>
            <div className="flex items-center justify-between">
                <span
                    className="text-[10px] font-medium px-2 py-0.5 rounded-full"
                    style={{ background: colors.soft, color: colors.color }}
                    data-testid="category-pill"
                >
                    {categoryLabel}
                </span>
                <ArrowRight
                    size={14}
                    className="text-muted-foreground opacity-0 group-hover:opacity-60 transition-opacity duration-200"
                />
            </div>
        </button>
    )
}

/* ──────────────────── NanoApp Type Card ──────────────────── */

const NANO_APP_COLORS: Record<string, { bg: string; text: string }> = {
    kanban: { bg: 'bg-blue-500/10', text: 'text-blue-600 dark:text-blue-400' },
    bug_tracker: { bg: 'bg-red-500/10', text: 'text-red-600 dark:text-red-400' },
    checklist: { bg: 'bg-green-500/10', text: 'text-green-600 dark:text-green-400' },
    flashcards: { bg: 'bg-amber-500/10', text: 'text-amber-600 dark:text-amber-400' },
    quiz: { bg: 'bg-purple-500/10', text: 'text-purple-600 dark:text-purple-400' },
    expense_tracker: { bg: 'bg-emerald-500/10', text: 'text-emerald-600 dark:text-emerald-400' },
    study_planner: { bg: 'bg-indigo-500/10', text: 'text-indigo-600 dark:text-indigo-400' },
    data_table: { bg: 'bg-cyan-500/10', text: 'text-cyan-600 dark:text-cyan-400' },
    summary: { bg: 'bg-orange-500/10', text: 'text-orange-600 dark:text-orange-400' },
    comparison: { bg: 'bg-pink-500/10', text: 'text-pink-600 dark:text-pink-400' },
    contract_review: { bg: 'bg-slate-500/10', text: 'text-slate-600 dark:text-slate-400' },
    meeting_notes: { bg: 'bg-teal-500/10', text: 'text-teal-600 dark:text-teal-400' },
}

function NanoAppCard({ app, onClick }: { app: NanoAppType; onClick: () => void }) {
    const IconComp = ICON_MAP[app.icon] || Sparkles
    const colors = NANO_APP_COLORS[app.id] || { bg: 'bg-primary/10', text: 'text-primary' }
    return (
        <button
            onClick={onClick}
            className="group p-4 sm:p-5 rounded-2xl border border-border bg-card text-left
                       shadow-sm transition-all duration-200 hover:border-primary hover-lift
                       relative overflow-hidden focus:outline-none focus:ring-2 focus:ring-primary/30"
        >
            <div className="absolute top-0 left-0 bottom-0 w-[3px] bg-primary/0 group-hover:bg-primary transition-colors" />
            <div className="flex items-center gap-3.5">
                <div className={`w-9 h-9 sm:w-10 sm:h-10 rounded-lg flex items-center justify-center shrink-0 ${colors.bg} transition-colors`}>
                    <IconComp size={18} className={`${colors.text} transition-colors`} />
                </div>
                <div className="min-w-0">
                    <div className="text-sm font-medium text-foreground leading-tight truncate">{app.name}</div>
                    <div className="text-xs text-muted-foreground mt-0.5 truncate">{app.description}</div>
                </div>
            </div>
        </button>
    )
}
