"use client"

import { useEffect, useState } from "react"
import api from "@/lib/api"
import { trackEvent } from "@/lib/analytics"
import { toast } from "sonner"
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Button } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/skeleton"

interface UserProfile {
    display_name: string | null
    email: string
}

export function ProfileSettings() {
    const [loading, setLoading] = useState(true)
    const [saving, setSaving] = useState(false)
    const [original, setOriginal] = useState<UserProfile | null>(null)
    const [displayName, setDisplayName] = useState("")
    const [email, setEmail] = useState("")

    useEffect(() => {
        async function fetchProfile() {
            try {
                const res = await api.get("/users/me")
                const user = res.data
                const name = user.profile?.display_name || user.name || ""
                const userEmail = user.email || ""
                setDisplayName(name)
                setEmail(userEmail)
                setOriginal({ display_name: name, email: userEmail })
            } catch {
                toast.error("Failed to load profile")
            } finally {
                setLoading(false)
            }
        }
        fetchProfile()
    }, [])

    const hasChanges = original !== null && displayName !== original.display_name

    const handleSave = async () => {
        setSaving(true)
        try {
            await api.patch("/users/me/profile", { display_name: displayName })
            setOriginal({ display_name: displayName, email })
            trackEvent('settings_changed', { setting: 'display_name' })
            toast.success("Profile updated")
        } catch {
            toast.error("Failed to update profile")
        } finally {
            setSaving(false)
        }
    }

    return (
        <div className="space-y-6">
            <div>
                <h2 className="text-2xl font-bold text-foreground">Profile</h2>
                <p className="text-muted-foreground mt-1">Manage your personal information</p>
            </div>

            <Card>
                <CardHeader>
                    <CardTitle>Personal Information</CardTitle>
                    <CardDescription>Update your display name and view your account email</CardDescription>
                </CardHeader>
                <CardContent className="space-y-4">
                    {loading ? (
                        <div className="space-y-4">
                            <Skeleton className="h-10 w-full" />
                            <Skeleton className="h-10 w-full" />
                        </div>
                    ) : (
                        <>
                            <div className="space-y-2">
                                <Label htmlFor="display-name">Display Name</Label>
                                <Input
                                    id="display-name"
                                    value={displayName}
                                    onChange={(e) => setDisplayName(e.target.value)}
                                    placeholder="Your name"
                                />
                            </div>
                            <div className="space-y-2">
                                <Label htmlFor="email">Email</Label>
                                <Input
                                    id="email"
                                    value={email}
                                    disabled
                                    className="text-muted-foreground"
                                />
                                <p className="text-xs text-muted-foreground">
                                    Contact support to change your email address
                                </p>
                            </div>
                            <div className="flex justify-end pt-2">
                                <Button
                                    onClick={handleSave}
                                    disabled={!hasChanges || saving}
                                >
                                    {saving ? "Saving..." : "Save changes"}
                                </Button>
                            </div>
                        </>
                    )}
                </CardContent>
            </Card>
        </div>
    )
}
