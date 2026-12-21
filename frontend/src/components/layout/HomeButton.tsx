import { useRouter } from "next/navigation"
import { Home } from "lucide-react"

export function HomeButton() {
    const router = useRouter()

    return (
        <button
            onClick={() => router.push('/chat')}
            className="flex items-center gap-2 text-muted-foreground hover:text-foreground transition"
        >
            <Home className="w-5 h-5" />
            <span className="text-sm font-medium">Home</span>
        </button>
    )
}
