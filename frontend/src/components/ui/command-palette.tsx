"use client"

import * as React from "react"
import { Command as CommandPrimitive } from "cmdk"
import { useRouter } from "next/navigation"
import { motion, AnimatePresence } from "framer-motion"
import {
    Search,
    FileText,
    MessageSquare,
    Settings,
    BarChart3,
    LogOut,
    Moon,
    Sun,
    Home,
    FolderOpen,
    Plus,
    History,
    X,
} from "lucide-react"
import { cn } from "@/lib/utils"
import { useTheme } from "@/components/theme-provider"

/* ---------------------------------
   Command Primitive Components
   --------------------------------- */

const Command = React.forwardRef<
    React.ElementRef<typeof CommandPrimitive>,
    React.ComponentPropsWithoutRef<typeof CommandPrimitive>
>(({ className, ...props }, ref) => (
    <CommandPrimitive
        ref={ref}
        className={cn(
            "flex h-full w-full flex-col overflow-hidden rounded-xl bg-popover text-popover-foreground",
            className
        )}
        {...props}
    />
))
Command.displayName = CommandPrimitive.displayName

const CommandInput = React.forwardRef<
    React.ElementRef<typeof CommandPrimitive.Input>,
    React.ComponentPropsWithoutRef<typeof CommandPrimitive.Input>
>(({ className, ...props }, ref) => (
    <div className="flex items-center border-b px-4" cmdk-input-wrapper="">
        <Search className="mr-3 h-5 w-5 shrink-0 text-muted-foreground" />
        <CommandPrimitive.Input
            ref={ref}
            className={cn(
                "flex h-14 w-full rounded-md bg-transparent py-3 text-base outline-none placeholder:text-muted-foreground disabled:cursor-not-allowed disabled:opacity-50",
                className
            )}
            {...props}
        />
    </div>
))
CommandInput.displayName = CommandPrimitive.Input.displayName

const CommandList = React.forwardRef<
    React.ElementRef<typeof CommandPrimitive.List>,
    React.ComponentPropsWithoutRef<typeof CommandPrimitive.List>
>(({ className, ...props }, ref) => (
    <CommandPrimitive.List
        ref={ref}
        className={cn("max-h-[400px] overflow-y-auto overflow-x-hidden p-2", className)}
        {...props}
    />
))
CommandList.displayName = CommandPrimitive.List.displayName

const CommandEmpty = React.forwardRef<
    React.ElementRef<typeof CommandPrimitive.Empty>,
    React.ComponentPropsWithoutRef<typeof CommandPrimitive.Empty>
>((props, ref) => (
    <CommandPrimitive.Empty
        ref={ref}
        className="py-8 text-center text-sm text-muted-foreground"
        {...props}
    />
))
CommandEmpty.displayName = CommandPrimitive.Empty.displayName

const CommandGroup = React.forwardRef<
    React.ElementRef<typeof CommandPrimitive.Group>,
    React.ComponentPropsWithoutRef<typeof CommandPrimitive.Group>
>(({ className, ...props }, ref) => (
    <CommandPrimitive.Group
        ref={ref}
        className={cn(
            "overflow-hidden p-1 text-foreground [&_[cmdk-group-heading]]:px-2 [&_[cmdk-group-heading]]:py-1.5 [&_[cmdk-group-heading]]:text-xs [&_[cmdk-group-heading]]:font-medium [&_[cmdk-group-heading]]:text-muted-foreground",
            className
        )}
        {...props}
    />
))
CommandGroup.displayName = CommandPrimitive.Group.displayName

const CommandSeparator = React.forwardRef<
    React.ElementRef<typeof CommandPrimitive.Separator>,
    React.ComponentPropsWithoutRef<typeof CommandPrimitive.Separator>
>(({ className, ...props }, ref) => (
    <CommandPrimitive.Separator
        ref={ref}
        className={cn("-mx-1 my-1 h-px bg-border", className)}
        {...props}
    />
))
CommandSeparator.displayName = CommandPrimitive.Separator.displayName

const CommandItem = React.forwardRef<
    React.ElementRef<typeof CommandPrimitive.Item>,
    React.ComponentPropsWithoutRef<typeof CommandPrimitive.Item>
>(({ className, ...props }, ref) => (
    <CommandPrimitive.Item
        ref={ref}
        className={cn(
            "relative flex cursor-pointer select-none items-center gap-3 rounded-lg px-3 py-2.5 text-sm outline-none",
            "data-[selected=true]:bg-accent data-[selected=true]:text-accent-foreground",
            "data-[disabled=true]:pointer-events-none data-[disabled=true]:opacity-50",
            "transition-colors duration-150",
            className
        )}
        {...props}
    />
))
CommandItem.displayName = CommandPrimitive.Item.displayName

const CommandShortcut = ({
    className,
    ...props
}: React.HTMLAttributes<HTMLSpanElement>) => (
    <span
        className={cn(
            "ml-auto text-xs tracking-widest text-muted-foreground",
            className
        )}
        {...props}
    />
)
CommandShortcut.displayName = "CommandShortcut"

/* ---------------------------------
   Command Palette Dialog
   --------------------------------- */

interface CommandPaletteProps {
    open?: boolean
    onOpenChange?: (open: boolean) => void
}

export function CommandPalette({ open, onOpenChange }: CommandPaletteProps) {
    const [isOpen, setIsOpen] = React.useState(false)
    const router = useRouter()
    const { theme, setTheme } = useTheme()

    const isControlled = open !== undefined
    const isDialogOpen = isControlled ? open : isOpen
    const setDialogOpen = isControlled ? onOpenChange! : setIsOpen

    // Handle keyboard shortcut
    React.useEffect(() => {
        const down = (e: KeyboardEvent) => {
            if (e.key === "k" && (e.metaKey || e.ctrlKey)) {
                e.preventDefault()
                setDialogOpen(!isDialogOpen)
            }
            if (e.key === "Escape") {
                setDialogOpen(false)
            }
        }

        document.addEventListener("keydown", down)
        return () => document.removeEventListener("keydown", down)
    }, [isDialogOpen, setDialogOpen])

    const runCommand = React.useCallback((command: () => void) => {
        setDialogOpen(false)
        command()
    }, [setDialogOpen])

    return (
        <AnimatePresence>
            {isDialogOpen && (
                <>
                    {/* Backdrop */}
                    <motion.div
                        className="fixed inset-0 z-50 bg-black/50 backdrop-blur-sm"
                        initial={{ opacity: 0 }}
                        animate={{ opacity: 1 }}
                        exit={{ opacity: 0 }}
                        onClick={() => setDialogOpen(false)}
                    />

                    {/* Dialog */}
                    <motion.div
                        className="fixed left-1/2 top-[20%] z-50 w-full max-w-xl -translate-x-1/2"
                        initial={{ opacity: 0, scale: 0.95, y: -20 }}
                        animate={{ opacity: 1, scale: 1, y: 0 }}
                        exit={{ opacity: 0, scale: 0.95, y: -20 }}
                        transition={{ type: "spring", duration: 0.3, bounce: 0.1 }}
                    >
                        <Command className="border shadow-2xl">
                            <CommandInput placeholder="Search or type a command..." autoFocus />
                            <CommandList>
                                <CommandEmpty>No results found.</CommandEmpty>

                                {/* Quick Actions */}
                                <CommandGroup heading="Quick Actions">
                                    <CommandItem onSelect={() => runCommand(() => router.push("/chat"))}>
                                        <Home className="h-4 w-4" />
                                        <span>Go Home</span>
                                        <CommandShortcut>⌘H</CommandShortcut>
                                    </CommandItem>
                                    <CommandItem onSelect={() => runCommand(() => router.push("/chat/new"))}>
                                        <Plus className="h-4 w-4" />
                                        <span>New Chat</span>
                                        <CommandShortcut>⌘N</CommandShortcut>
                                    </CommandItem>
                                </CommandGroup>

                                <CommandSeparator />

                                {/* Navigation */}
                                <CommandGroup heading="Navigate">
                                    <CommandItem onSelect={() => runCommand(() => router.push("/documents"))}>
                                        <FileText className="h-4 w-4" />
                                        <span>Documents</span>
                                    </CommandItem>
                                    <CommandItem onSelect={() => runCommand(() => router.push("/chat"))}>
                                        <History className="h-4 w-4" />
                                        <span>Chat Sessions</span>
                                    </CommandItem>
                                    <CommandItem onSelect={() => runCommand(() => router.push("/settings?tab=usage"))}>
                                        <BarChart3 className="h-4 w-4" />
                                        <span>Usage</span>
                                    </CommandItem>
                                    <CommandItem onSelect={() => runCommand(() => router.push("/settings"))}>
                                        <Settings className="h-4 w-4" />
                                        <span>Settings</span>
                                    </CommandItem>
                                </CommandGroup>

                                <CommandSeparator />

                                {/* Theme */}
                                <CommandGroup heading="Appearance">
                                    <CommandItem
                                        onSelect={() => runCommand(() => setTheme(theme === "dark" ? "light" : "dark"))}
                                    >
                                        {theme === "dark" ? (
                                            <Sun className="h-4 w-4" />
                                        ) : (
                                            <Moon className="h-4 w-4" />
                                        )}
                                        <span>Toggle {theme === "dark" ? "Light" : "Dark"} Mode</span>
                                        <CommandShortcut>⌘D</CommandShortcut>
                                    </CommandItem>
                                </CommandGroup>
                            </CommandList>

                            {/* Footer */}
                            <div className="flex items-center justify-between border-t px-4 py-2 text-xs text-muted-foreground">
                                <div className="flex items-center gap-2">
                                    <kbd className="rounded bg-muted px-1.5 py-0.5 font-mono">↑↓</kbd>
                                    <span>Navigate</span>
                                </div>
                                <div className="flex items-center gap-2">
                                    <kbd className="rounded bg-muted px-1.5 py-0.5 font-mono">↵</kbd>
                                    <span>Select</span>
                                </div>
                                <div className="flex items-center gap-2">
                                    <kbd className="rounded bg-muted px-1.5 py-0.5 font-mono">esc</kbd>
                                    <span>Close</span>
                                </div>
                            </div>
                        </Command>
                    </motion.div>
                </>
            )}
        </AnimatePresence>
    )
}

/* ---------------------------------
   Command Palette Trigger Button
   --------------------------------- */

interface CommandPaletteTriggerProps {
    className?: string
}

export function CommandPaletteTrigger({ className }: CommandPaletteTriggerProps) {
    const [open, setOpen] = React.useState(false)

    return (
        <>
            <button
                onClick={() => setOpen(true)}
                className={cn(
                    "flex items-center gap-2 rounded-lg border bg-background px-3 py-2 text-sm text-muted-foreground shadow-sm transition-all hover:bg-accent hover:text-accent-foreground",
                    className
                )}
            >
                <Search className="h-4 w-4" />
                <span className="hidden sm:inline">Search...</span>
                <kbd className="pointer-events-none hidden h-5 select-none items-center gap-1 rounded border bg-muted px-1.5 font-mono text-xs font-medium sm:flex">
                    <span className="text-xs">⌘</span>K
                </kbd>
            </button>
            <CommandPalette open={open} onOpenChange={setOpen} />
        </>
    )
}

/* ---------------------------------
   Hook for programmatic control
   --------------------------------- */

export function useCommandPalette() {
    const [open, setOpen] = React.useState(false)

    const toggle = React.useCallback(() => setOpen((prev) => !prev), [])
    const openPalette = React.useCallback(() => setOpen(true), [])
    const closePalette = React.useCallback(() => setOpen(false), [])

    return {
        open,
        setOpen,
        toggle,
        openPalette,
        closePalette,
    }
}

export {
    Command,
    CommandInput,
    CommandList,
    CommandEmpty,
    CommandGroup,
    CommandItem,
    CommandShortcut,
    CommandSeparator,
}
